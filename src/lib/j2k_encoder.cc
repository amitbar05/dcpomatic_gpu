/*
    Copyright (C) 2012-2021 Carl Hetherington <cth@carlh.net>

    This file is part of DCP-o-matic.

    DCP-o-matic is free software; you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation; either version 2 of the License, or
    (at your option) any later version.

    DCP-o-matic is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with DCP-o-matic.  If not, see <http://www.gnu.org/licenses/>.

*/


/** @file src/j2k_encoder.cc
 *  @brief J2K encoder class.
 */


#include "config.h"
#include "cross.h"
#include "dcp_video.h"
#include "dcpomatic_log.h"
#include "encode_server_description.h"
#include "encode_server_finder.h"
#include "exceptions.h"
#include "film.h"
#ifdef DCPOMATIC_GAIL
#include "gail_j2k_encoder_thread.h"
#endif
#ifdef DCPOMATIC_GROK
#include "grok/context.h"
#include "grok_j2k_encoder_thread.h"
#endif
#ifdef DCPOMATIC_SLANG
#include "slang_config.h"
#include "slang_j2k_encoder_thread.h"
#endif
#include "j2k_encoder.h"
#include "log.h"
#include "openjpeg_j2k_encoder_thread.h"
#include "player_video.h"
#include "remote_j2k_encoder_thread.h"
#include "util.h"
#include "writer.h"
#include <libcxml/cxml.h>
#include <fmt/format.h>
#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

#include "i18n.h"


using std::dynamic_pointer_cast;
using std::exception;
using std::list;
using std::make_shared;
using std::shared_ptr;
using dcp::Data;
using namespace dcpomatic;

#ifdef DCPOMATIC_GROK

namespace grk_plugin {

IMessengerLogger* sLogger = nullptr;

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
void setMessengerLogger(grk_plugin::IMessengerLogger* logger)
{
 	delete sLogger;
 	sLogger = logger;
}
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
grk_plugin::IMessengerLogger* getMessengerLogger(void)
{
	return sLogger;
}

}

#endif


/** @param film Film that we are encoding.
 *  @param writer Writer that we are using.
 */
J2KEncoder::J2KEncoder(shared_ptr<const Film> film, Writer& writer)
	: VideoEncoder(film, writer)
	, _waker(Waker::Reason::ENCODING)
#ifdef DCPOMATIC_GROK
	, _give_up(false)
#endif
#ifdef DCPOMATIC_GAIL
	, _gail(film)
#endif
{
#ifdef DCPOMATIC_GROK
	auto grok = Config::instance()->grok();
	_dcpomatic_context = new grk_plugin::DcpomaticContext(film, writer, _history, grok.binary_location);
	auto config = Config::instance();
	if (config->enable_gpu() && config->gpu_library() == GPULibrary::GROK) {
		_context = new grk_plugin::GrokContext(_dcpomatic_context);
	}
#endif
}


J2KEncoder::~J2KEncoder()
{
	_server_found_connection.disconnect();

	/* One of our encoder threads may be waiting on Writer::write() to return, if that method
	 * is blocked with the writer queue full waiting for _full_condition.  In that case, the
	 * attempt to terminate the encoder threads below (in terminate_threads()) will fail because
	 * the encoder thread waiting for ::write() will have interruption disabled.
	 *
	 * To work around that, make the writer into a zombie to unblock any pending write()s and
	 * not block on any future ones.
	 */
	_writer.zombify();

	terminate_threads();

#ifdef DCPOMATIC_GROK
	delete _context;
	delete _dcpomatic_context;
#endif
}




void
J2KEncoder::servers_list_changed()
{
	auto config = Config::instance();

	int openjpeg = 0;
	int gpu = 0;

	if (config->enable_gpu() && config->gpu_library() == GPULibrary::METAL) {
		/* Metal (via OpenJPEG) */
		openjpeg = config->master_encoding_threads();
	} else if (config->enable_gpu()) {
		/* Other GPU */
		gpu = config->master_encoding_threads();
	} else {
		openjpeg = config->master_encoding_threads();
	}

#ifdef DCPOMATIC_SLANG
	/* GUI/config switch (Preferences -> GPU (Slang)) or the original env
	 * flag -- either enables the GPU path. */
	auto const slang_enable = slang_path_enabled();

	/* Optional heterogeneous CPU+GPU encode (opt-in via DCPOMATIC_SLANG_HETERO):
	 * normally, when the Slang GPU path is on we run GPU feeder threads only
	 * (cpu=0), exactly as before.  When DCPOMATIC_SLANG_HETERO is set, we ALSO
	 * keep a CPU (OpenJPEG) pool running so CPU cores and GPU(s) both drain the
	 * shared frame queue.  NOTE: measured to REGRESS on a fast-CPU / single-slow-
	 * GPU box (the in-order writer stalls behind the ~10x-slower GPU frames), so
	 * it is off by default; useful on CPU-poor or GPU-rich machines.
	 * DCPOMATIC_SLANG_GPU_THREADS sets the Slang feeder-thread count (default:
	 * heterogeneous=2, otherwise the full master pool), and Config::Slang::
	 * workers -- the simple interface's Settings screen and Preferences -> GPU
	 * (Slang) -- is the persistent way to set the same thing; the env var wins
	 * over it so a debugging session is never overridden by the saved config.
	 * With the Slang path off, upstream's counts above stand. */
	bool const slang_hetero = slang_enable && getenv("DCPOMATIC_SLANG_HETERO");
	if (slang_enable) {
		int slang_gpu = 0;
		char const* g = getenv("DCPOMATIC_SLANG_GPU_THREADS");
		if (g) {
			slang_gpu = atoi(g);
		} else if (config->slang().workers > 0) {
			slang_gpu = config->slang().workers;
		} else {
			slang_gpu = slang_hetero ? 2 : config->master_encoding_threads();
		}
		if (slang_gpu < 1) {
			slang_gpu = 1;
		}
		if (slang_gpu > config->master_encoding_threads()) {
			slang_gpu = config->master_encoding_threads();
		}
		/* The Slang path takes the counts over: GPU feeder threads only, or
		 * with DCPOMATIC_SLANG_HETERO a CPU pool beside them. */
		gpu = slang_gpu;
		openjpeg = slang_hetero ? std::max(1, config->master_encoding_threads() - slang_gpu) : 0;
	}
#endif

	if (config->only_servers_encode()) {
		openjpeg = gpu = 0;
	}

#ifdef DCPOMATIC_SLANG
	LOG_GENERAL("Thread counts from: openjpeg={}, gpu={}, slang={}, hetero={}, only_servers={}, master={}",
	      openjpeg, gpu, slang_enable ? "yes" : "no", slang_hetero ? "yes" : "no",
	      config->only_servers_encode() ? "yes" : "no", config->master_encoding_threads());
#else
	LOG_GENERAL("Thread counts from: openjpeg={}, only_servers={}, master={}", config->enable_gpu() ? "yes" : "no",
	      config->only_servers_encode() ? "yes" : "no", config->master_encoding_threads());
#endif
	remake_threads(openjpeg, gpu, EncodeServerFinder::instance()->servers());
}


void
J2KEncoder::begin()
{
	_server_found_connection = EncodeServerFinder::instance()->ServersListChanged.connect(
		boost::bind(&J2KEncoder::servers_list_changed, this)
		);
	servers_list_changed();
}


void
J2KEncoder::pause()
{
#ifdef DCPOMATIC_GROK
	auto config = Config::instance();
	if (!config->enable_gpu() || config->gpu_library() != GPULibrary::GROK) {
		return;
	}

	/* XXX; the same problem may occur here as in the destructor, perhaps? */

	terminate_threads();

	/* Something might have been thrown during terminate_threads */
	rethrow();

	delete _context;
	_context = nullptr;
#endif
}


void J2KEncoder::resume()
{
#ifdef DCPOMATIC_GROK
	auto config = Config::instance();
	if (!config->enable_gpu() || config->gpu_library() != GPULibrary::GROK) {
		return;
	}

	_context = new grk_plugin::GrokContext(_dcpomatic_context);
	servers_list_changed();
#endif
}


void
J2KEncoder::end()
{
	boost::mutex::scoped_lock lock(_queue_mutex);

	LOG_GENERAL(N_("Clearing queue of {} ({} in flight)"), _queue.size(), _frames_in_flight);

	/* Keep waking workers until the queue is empty AND no thread is still
	 * holding a frame.  The second half is the fix for the export-tail
	 * failure: the queue drains the instant the last frames are popped, and
	 * terminate_threads() below then interrupts threads that are mid-encode.
	 * An interrupted Slang socket wait is indistinguishable from a dead
	 * socket, so those frames were requeued and the mop-up CPU-encoded them,
	 * failing an export whose frames the GPU server had all encoded.
	 *
	 * Bounded so a genuinely stuck worker still fails loudly rather than
	 * hanging the export: the wait is milliseconds in the normal case (a
	 * frame encode is ~0.1-0.3s), and the ceiling matches the socket
	 * layer's own SOCKET_DEADLINE_S, after which a wedged request gives up
	 * on its own and the frame is requeued. */
	auto const idle_deadline = boost::posix_time::microsec_clock::universal_time() +
		boost::posix_time::seconds(180);
	while (!_queue.empty() || _frames_in_flight > 0) {
		rethrow();
		/* Timed for the same reason as in encode(): all-threads-dead must
		   surface the stored exception, not deadlock. */
		if (!_full_condition.timed_wait(lock, boost::posix_time::milliseconds(500))) {
			if (_queue.empty() && _frames_in_flight > 0 &&
			    boost::posix_time::microsec_clock::universal_time() >= idle_deadline) {
				LOG_ERROR(N_("Encoder threads still hold {} frame(s) after 180s; terminating them, which will fail the export"), _frames_in_flight);
				break;
			}
		}
	}
	lock.unlock();

	LOG_GENERAL(N_("Terminating encoder threads"));

	terminate_threads();

	/* Something might have been thrown during terminate_threads */
	rethrow();

	LOG_GENERAL(N_("Mopping up {}"), _queue.size());

	/* An "A8" guard used to sit here: while the Slang GPU path could run the HT
	   (JPEG 2000 Part 15) block coder, the mop-up loop below -- which encodes
	   whatever is left in the queue locally with OpenJPEG, i.e. Part 1 -- would
	   have spliced Part-1 frames into an HTJ2K reel MXF, so it refused to run
	   and failed the export instead.  The HT coder was removed from this
	   integration on 2026-07-31 (Part 15 is not what a DCI DCP carries) and MQ
	   (Part 1) is now the only coder, so the local mop-up produces the same
	   codestream family the GPU threads do and there is nothing left to
	   protect.  Anything that ever reintroduces a second coder has to
	   reintroduce this guard with it. */

	/* The following sequence of events can occur in the above code:
	     1. a remote worker takes the last image off the queue
	     2. the loop above terminates
	     3. the remote worker fails to encode the image and puts it back on the queue
	     4. the remote worker is then terminated by terminate_threads

	     So just mop up anything left in the queue here.
	*/
	int cpu_fallback_frames = 0;
	for (auto & i: _queue) {
#ifdef DCPOMATIC_GROK
		auto config = Config::instance();
		if (config->enable_gpu() && config->gpu_library() == GPULibrary::GROK) {
			if (!_context->scheduleCompress(i)){
				LOG_GENERAL(N_("[{}] J2KEncoder thread pushes frame {} back onto queue after failure"), thread_id(), i.index());
				// handle error
			}
		} else {
#else
		{
#endif
			LOG_ERROR(N_("Encode left-over frame {}: the GPU path did not return it, so it is being encoded on the CPU and the export will FAIL"), i.index());
			++cpu_fallback_frames;
			try {
				_writer.write(
					make_shared<dcp::ArrayData>(i.encode_locally()),
					i.index(),
					i.eyes()
					);
				frame_done(i.eyes());
			} catch (std::exception& e) {
				LOG_ERROR(N_("Local encode failed ({})"), e.what());
			}
		}
	}

#ifdef DCPOMATIC_GROK
	delete _context;
	_context = nullptr;
#endif

	if (cpu_fallback_frames > 0) {
		/* A leftover frame is one the Slang threads could not encode (their
		 * encode_locked() returns {} on a transport error, and run() requeues
		 * it). Encoding it locally here bypasses the GPU frame server's
		 * rate/geometry contract and verify_encode_contract, so the reel is
		 * not the one the film asked for. Delivering it silently was the
		 * round-25 finding; fail loudly instead — the caller's job reports
		 * this and leaves no package behind. */
		throw std::runtime_error(fmt::format(
			"{} frame(s) reached the end of the export without a GPU encode and had to be "
			"encoded on the CPU.  They bypassed the GPU frame server's rate and geometry "
			"contract, so this DCP is not a valid GPU export.  Check the encoder log, "
			"restart frame_server.py, and export again.",
			cpu_fallback_frames));
	}
}


/** Should be called when a frame has been encoded successfully */
void
J2KEncoder::frame_done(Eyes eyes)
{
	if (eyes == Eyes::BOTH || eyes == Eyes::LEFT) {
		_history.event();
	}
}


/** Called to request encoding of the next video frame in the DCP.  This is called in order,
 *  so each time the supplied frame is the one after the previous one.
 *  pv represents one video frame, and could be empty if there is nothing to encode
 *  for this DCP frame.
 *
 *  @param pv PlayerVideo to encode.
 *  @param time Time of \p pv within the DCP.
 */
void
J2KEncoder::encode(shared_ptr<PlayerVideo> pv, DCPTime time)
{
#ifdef DCPOMATIC_GROK
	if (_give_up) {
		throw EncodeError(_("GPU acceleration is enabled but the grok decoder is not working.  Please check your configuration and license, and ensure that you are connected to the internet."));
	}
#endif

	_waker.nudge();

	size_t threads = 0;
	{
		boost::mutex::scoped_lock lm(_threads_mutex);
		threads = _threads.size();
	}

	boost::mutex::scoped_lock queue_lock(_queue_mutex);

	/* Wait until the queue has gone down a bit.  Allow one thing in the queue even
	   when there are no threads.

	   DCPOMATIC_SLANG: the wait must be timed and re-check rethrow() — if every
	   encoder thread has died with a stored exception (e.g. the Slang thread
	   refusing to encode with the wrong coder), nothing will ever pop the queue
	   or signal this condition, and an untimed wait deadlocks the export
	   instead of failing it with the stored error.
	*/
	while (_queue.size() >= (threads * 2) + 1) {
		LOG_TIMING("decoder-sleep queue={} threads={}", _queue.size(), threads);
#ifdef DCPOMATIC_SLANG
		rethrow();
		_full_condition.timed_wait(queue_lock, boost::posix_time::milliseconds(500));
#else
		_full_condition.wait(queue_lock);
#endif
		LOG_TIMING("decoder-wake queue={} threads={}", _queue.size(), threads);
	}

	_writer.rethrow();
	/* Re-throw any exception raised by one of our threads.  If more
	   than one has thrown an exception, only one will be rethrown, I think;
	   but then, if that happens something has gone badly wrong.
	*/
	rethrow();

	auto const position = time.frames_floor(_film->video_frame_rate());

	if (_writer.can_fake_write(position)) {
		/* We can fake-write this frame */
		LOG_DEBUG_ENCODE("Frame @ {} FAKE", to_string(time));
		_writer.fake_write(position, pv->eyes());
		frame_done(pv->eyes());
	} else if (pv->has_j2k() && _film->reuse_behaviour() == Film::ReuseBehaviour::RE_WRAP) {
		LOG_DEBUG_ENCODE("Frame @ {} J2K", to_string(time));
		/* This frame already has J2K data, so just write it */
		_writer.write(pv->j2k(), position, pv->eyes());
		frame_done(pv->eyes());
	} else if (_last_player_video[pv->eyes()] && _writer.can_repeat(position) && pv->same(_last_player_video[pv->eyes()])) {
		LOG_DEBUG_ENCODE("Frame @ {} REPEAT", to_string(time));
		_writer.repeat(position, pv->eyes());
		frame_done(pv->eyes());
	} else {
		LOG_DEBUG_ENCODE("Frame @ {} ENCODE", to_string(time));
		/* Queue this new frame for encoding */
		LOG_TIMING("add-frame-to-queue queue={}", _queue.size());
		auto dcpv = DCPVideo(
				pv,
				position,
				_film->video_frame_rate(),
				_film->video_bit_rate(VideoEncoding::JPEG2000),
				_film->resolution()
				);
		_queue.push_back(dcpv);

		/* The queue might not be empty any more, so notify anything which is
		   waiting on that.
		*/
		_empty_condition.notify_all();
	}

	_last_player_video[pv->eyes()] = pv;
}


void
J2KEncoder::terminate_threads()
{
	boost::mutex::scoped_lock lm(_threads_mutex);
	boost::this_thread::disable_interruption dis;

	for (auto& thread: _threads) {
		thread->stop();
	}

	_threads.clear();
	_ending = true;
}


void
J2KEncoder::remake_threads(int openjpeg, int gpu, list<EncodeServerDescription> servers)
{
	LOG_GENERAL("Making threads: OpenJPEG={}, GPU={}, Remote={}", openjpeg, gpu, servers.size());
	if ((openjpeg + gpu + servers.size()) == 0) {
		/* Make at least one thread, even if all else fails.  Maybe we are configured
		 * for "only servers encode" but no servers have been registered yet.
		 */
		++openjpeg;
	}

	boost::mutex::scoped_lock lm(_threads_mutex);
	if (_ending) {
		return;
	}

	auto remove_threads = [this](int wanted, int current, std::function<bool (shared_ptr<J2KEncoderThread>)> predicate) {
		for (auto i = wanted; i < current; ++i) {
			auto iter = std::find_if(_threads.begin(), _threads.end(), predicate);
			if (iter != _threads.end()) {
				(*iter)->stop();
				_threads.erase(iter);
			}
		}
	};


	/* OpenJPEG */

	auto const is_openjpeg_thread = [](shared_ptr<J2KEncoderThread> thread) {
		return static_cast<bool>(dynamic_pointer_cast<OpenJPEGJ2KEncoderThread>(thread));
	};

	auto const current_openjpeg_threads = std::count_if(_threads.begin(), _threads.end(), is_openjpeg_thread);

	for (auto i = current_openjpeg_threads; i < openjpeg; ++i) {
		auto thread = make_shared<OpenJPEGJ2KEncoderThread>(*this);
		thread->start();
		_threads.push_back(thread);
	}

	remove_threads(openjpeg, current_openjpeg_threads, is_openjpeg_thread);

#if defined(DCPOMATIC_SLANG) || defined(DCPOMATIC_GROK) || defined(DCPOMATIC_GAIL)
	/* Exactly one GPU pool owns the GPU count.  servers_list_changed() hands
	 * it to the Slang path whenever that is enabled, whatever upstream's own
	 * switch says, so upstream's pools run only while their switch is on AND
	 * Slang is off, and the Slang pool only while Slang is on. */
	bool const slang_on =
#ifdef DCPOMATIC_SLANG
		slang_path_enabled()
#else
		false
#endif
		;
#endif
#if defined(DCPOMATIC_GROK) || defined(DCPOMATIC_GAIL)
	/* Upstream's pools get the count only while their own switch is on and
	 * Slang is off; otherwise they are drained, not merely skipped, so that
	 * turning Slang on retires the Gail or Grok threads that were running. */
	int const upstream_threads = (Config::instance()->enable_gpu() && !slang_on) ? gpu : 0;
#endif

#ifdef DCPOMATIC_GROK
	if (Config::instance()->gpu_library() == GPULibrary::GROK) {
		auto const is_grok_thread = [](shared_ptr<J2KEncoderThread> thread) {
			return static_cast<bool>(dynamic_pointer_cast<GrokJ2KEncoderThread>(thread));
		};

		auto const current_gpu_threads = std::count_if(_threads.begin(), _threads.end(), is_grok_thread);

		for (auto i = current_gpu_threads; i < upstream_threads; ++i) {
			auto thread = make_shared<GrokJ2KEncoderThread>(*this, _context);
			thread->start();
			_threads.push_back(thread);
		}

		remove_threads(upstream_threads, current_gpu_threads, is_grok_thread);
	}
#endif

#ifdef DCPOMATIC_GAIL
	if (Config::instance()->gpu_library() == GPULibrary::GAIL) {
		auto const is_gail_thread = [](shared_ptr<J2KEncoderThread> thread) {
			return static_cast<bool>(dynamic_pointer_cast<GailJ2KEncoderThread>(thread));
		};

		auto const current_gail_threads = std::count_if(_threads.begin(), _threads.end(), is_gail_thread);

		for (auto i = current_gail_threads; i < upstream_threads; ++i) {
			auto thread = make_shared<GailJ2KEncoderThread>(*this, _gail);
			thread->start();
			_threads.push_back(thread);
		}

		remove_threads(upstream_threads, current_gail_threads, is_gail_thread);
	}
#endif

#ifdef DCPOMATIC_SLANG
	/* GPU (Slang/Vulkan, via the external frame server) */

	auto const is_slang_thread = [](shared_ptr<J2KEncoderThread> thread) {
		return static_cast<bool>(dynamic_pointer_cast<SlangJ2KEncoderThread>(thread));
	};

	auto const current_slang_threads = std::count_if(_threads.begin(), _threads.end(), is_slang_thread);

	/* The count is this pool's only while the Slang path is enabled (see
	 * slang_on above); with it off, upstream's GPU count is not ours, and
	 * any threads left here are drained. */
	int const slang_threads = slang_on ? gpu : 0;

	/* Multi-GPU: DCPOMATIC_SLANG_SOCKET may be a comma-separated list of sockets
	 * (one frame_server process per GPU). Round-robin the Slang feeder threads
	 * across them so the GPUs run in parallel — separate processes dodge the
	 * Python GIL that makes thread-based multi-GPU give zero speedup. */
	auto const slang_config = Config::instance()->slang();
	std::vector<std::string> sockets;
	{
		char const* sp = getenv("DCPOMATIC_SLANG_SOCKET");
		std::string s = sp ? sp : slang_config.socket;
		size_t pos = 0, comma;
		while ((comma = s.find(',', pos)) != std::string::npos) {
			if (comma > pos) sockets.push_back(s.substr(pos, comma - pos));
			pos = comma + 1;
		}
		if (pos < s.size()) sockets.push_back(s.substr(pos));
		if (sockets.empty()) sockets.push_back("/tmp/j2k_frames.sock");
	}
	/* An "A9" hunk used to sit here forcing the block coder to MQ under
	 * DCPOMATIC_SLANG_HETERO, because that mode shares one reel MXF between the
	 * OpenJPEG (Part-1) CPU threads and the Slang GPU thread(s) and an HT
	 * (Part-15) GPU thread would have made the track a mix of two codestream
	 * families.  The HT coder was removed on 2026-07-31, so every producer of
	 * that shared MXF is Part 1 unconditionally and there is nothing to force. */
	for (auto i = current_slang_threads; i < slang_threads; ++i) {
		auto thread = make_shared<SlangJ2KEncoderThread>(*this, sockets[i % sockets.size()]);
		thread->start();
		_threads.push_back(thread);
	}

	remove_threads(slang_threads, current_slang_threads, is_slang_thread);
#endif

	/* Remote */

	for (auto const& server: servers) {
		if (!server.current_link_version()) {
			continue;
		}

		auto is_remote_thread = [server](shared_ptr<J2KEncoderThread> thread) {
			auto remote = dynamic_pointer_cast<RemoteJ2KEncoderThread>(thread);
			return remote && remote->server().host_name() == server.host_name();
		};

		auto const current_threads = std::count_if(_threads.begin(), _threads.end(), is_remote_thread);

		auto const wanted_threads = server.threads();

		if (wanted_threads > current_threads) {
			LOG_GENERAL(N_("Adding {} worker threads for remote {}"), wanted_threads - current_threads, server.host_name());
		} else if (wanted_threads < current_threads) {
			LOG_GENERAL(N_("Removing {} worker threads for remote {}"), current_threads - wanted_threads, server.host_name());
		}

		for (auto i = current_threads; i < wanted_threads; ++i) {
			auto thread = make_shared<RemoteJ2KEncoderThread>(*this, server);
			thread->start();
			_threads.push_back(thread);
		}

		remove_threads(wanted_threads, current_threads, is_remote_thread);
	}

	_writer.set_encoder_threads(_threads.size());
}


DCPVideo
J2KEncoder::pop()
{
	boost::mutex::scoped_lock lock(_queue_mutex);
	while (_queue.empty()) {
		_empty_condition.wait(lock);
	}

	LOG_TIMING("encoder-wake thread={} queue={}", thread_id(), _queue.size());

	auto vf = _queue.front();
	_queue.pop_front();

	/* The frame is now held by this thread, outside the queue.  Count it so
	 * end() can tell "the queue is empty" from "the encoder is idle"; see
	 * _frames_in_flight. */
	++_frames_in_flight;

	_full_condition.notify_all();
	return vf;
}


void
J2KEncoder::retry(DCPVideo video)
{
#ifdef DCPOMATIC_GROK
	{
		/* We might be destroying or remaking these threads, and hopefully in that case we'll come back here
		 * to check again; we definitely don't want to block in that case waiting to be allowed to check
		 * _threads.
		 */
		boost::mutex::scoped_lock lock(_threads_mutex, boost::try_to_lock);
		if (lock) {
			auto is_grok_thread_with_errors = [](shared_ptr<const J2KEncoderThread> thread) {
				auto grok = dynamic_pointer_cast<const GrokJ2KEncoderThread>(thread);
				return grok && grok->errors();
			};

			_give_up = std::any_of(_threads.begin(), _threads.end(), is_grok_thread_with_errors);
		}
	}
#endif

	{
		boost::mutex::scoped_lock lock(_queue_mutex);
		_queue.push_front(video);
		/* This thread is done with the frame (it is back on the queue), so
		 * it no longer counts as in flight.  Decrement AFTER the push: a
		 * waiter that wakes between the two sees a non-empty queue and
		 * keeps waiting, which is the safe order. */
		--_frames_in_flight;
		if (_frames_in_flight <= 0) {
			_frames_in_flight = 0;
			_full_condition.notify_all();
		}
		_empty_condition.notify_all();
	}
}


void
J2KEncoder::write(shared_ptr<const dcp::Data> data, int index, Eyes eyes)
{
	{
		/* The frame is encoded and about to be handed to the writer, so it
		 * is no longer in flight.  Wake end() if the encoder is now idle.
		 * Keep this block separate from the writer call: holding
		 * _queue_mutex across _writer.write() would order the queue lock
		 * inside the writer's. */
		boost::mutex::scoped_lock lock(_queue_mutex);
		--_frames_in_flight;
		if (_frames_in_flight <= 0) {
			_frames_in_flight = 0;
			_full_condition.notify_all();
		}
	}
	_writer.write(data, index, eyes);
	frame_done(eyes);
}
