/*
    Copyright (C) 2026 the DCP-o-matic Slang GPU integration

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

#ifdef DCPOMATIC_SLANG

#include "slang_audio_analyse_job.h"
#include "slang_frame_client.h"
#include "audio_buffers.h"
#include "audio_content.h"
#include "audio_processor.h"
#include "config.h"
#include "content.h"
#include "dcpomatic_log.h"
#include "film.h"
#include "player.h"
#include "playlist.h"
#include <fmt/format.h>
#include <boost/thread.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>

#include "i18n.h"


using std::const_pointer_cast;
using std::make_shared;
using std::shared_ptr;
using std::string;
using namespace dcpomatic;

/* Accumulate roughly this many seconds of audio per J2KA request, rather than
 * one request per Player callback: a larger, less frequent GPU dispatch (and
 * socket round-trip) amortises the fixed per-dispatch overhead ~3x while
 * keeping the peak exact (a max/sum reduction is partition-independent). */
static int const AUDIO_BATCH_SECONDS = 4;

/* SLANG_AUTO_GAIN_MATH_BEGIN (kept dependency-free and inside these markers:
 * tests/test_slang_audio_gain_math.py slices it out and compiles it standalone,
 * so the case table below is executed rather than merely asserted in prose). */

/** The ABSOLUTE slang auto-gain, in dB, that should be in effect given the
 *  mix's NATURAL peak (i.e. with any previously-applied slang gain already
 *  backed out). This -- not the per-run change -- is the quantity `max_boost`
 *  bounds, mirroring audio_gpu.auto_gain_db, which likewise returns an
 *  absolute, capped gain.
 *
 *  The caller derives the per-run change as `result - prior` and must NOT clamp
 *  it again. An earlier version did, and that second clamp bounded the wrong
 *  quantity: `result - prior` is a boost above natural only when `prior` is
 *  zero; when `prior` is negative it is the CORRECTION of a previously-applied
 *  reduction, and the clamp fired spuriously. The failure it caused: a hot
 *  master (natural +2.5 dBFS) gets prior = -6.0; the operator then trims their
 *  own content gain by -12 dB (a normal edit -- mix_digest folds content gain
 *  in, so the idempotency cache correctly invalidates and the job re-runs).
 *  Effective natural is now -9.5 dBFS, so the absolute gain wanted is
 *  -3.5 - (-9.5) = +6.0 -- exactly AT and within the legal cap. But the per-run
 *  change is 6.0 - (-6.0) = 12.0, which the old clamp cut to 6.0: only half the
 *  correction was applied, the soundtrack shipped at -9.5 dBFS instead of -3.5,
 *  the shortfall was persisted in _slang_gain_abs_db AND the digest was stored,
 *  so every re-run hit the cache and the mix stayed 6 dB quiet permanently.
 *
 *  Case table for a FINITE cap (target -3.5, cap +6 -- the shipped cap is
 *  +20 dB, see MAX_BOOST_DB, but the capping behaviour is what needs a table
 *  and the test compiles this block with cap 6 to execute it; N = natural peak,
 *  D = this function's result, applied = D - prior, stored absolute = D):
 *    prior  0.0, N -3.5 (first run, already at target) -> D   0.0, applied   0.0
 *    prior  0.0, N +2.5 (hot master)                   -> D  -6.0, applied  -6.0
 *    prior -6.0, mix unchanged                         -> D  -6.0, applied   0.0 (idempotent)
 *    prior -6.0, operator trims content -12 dB         -> D  +6.0, applied +12.0 (the bug case)
 *    prior -6.0, operator raises content +12 dB        -> D -18.0, applied -12.0 (reduction, uncapped)
 *    prior +6.0, mix unchanged (boost capped short)    -> D  +6.0, applied   0.0 (idempotent)
 *    prior +6.0, content raised until N 0.0            -> D  -3.5, applied  -9.5
 *    prior +3.0, content now much quieter, N -30       -> D  +6.0, applied  +3.0 (capped short)
 *  In every row the absolute slang gain ending in effect is D, which is capped,
 *  so the boost-above-natural bound still holds -- it is now enforced on the
 *  quantity it actually describes.
 *
 *  NB the "changed content set" the removed clamp cited is NOT covered by a
 *  delta clamp, so nothing was lost: when content is added or removed, `prior`
 *  no longer describes the surviving content's baked gain, and a uniform
 *  set_gain() over the new set converges to the same wrong peak with or without
 *  the clamp (the clamp only spread the same error over more runs). Nor can it
 *  be fixed by invalidating `prior` whenever mix_digest changes -- the digest
 *  changes on every legitimate re-run too (that is what makes the job re-run at
 *  all), and dropping `prior` there would break the absolute/idempotent
 *  semantics for the ordinary trim-and-re-run case above. Tracking slang's
 *  contribution as one per-film scalar is the real limitation; it is left
 *  visible rather than papered over. */
static double
slang_auto_gain_absolute_db(double natural_peak_dbfs, double target_dbfs, double max_boost_db)
{
	double const want = target_dbfs - natural_peak_dbfs;
	/* Cap the BOOST only -- a reduction (want < 0) is left alone: a mix that is
	 * too hot must always be brought down, however far. */
	return want > max_boost_db ? max_boost_db : want;
}

/* SLANG_AUTO_GAIN_MATH_END */

/* SLANG_PEAK_SOURCE_BEGIN -- kept dependency-free and sliced out for a
 * standalone test the same way as the block just above (see
 * test_slang_audio_gain_math.py, which extracts both). Which peak source
 * `run()` trusts: the server's cumulative J2KA answer, or the local ground-
 * truth accumulator computed unconditionally over every sample regardless of
 * server reachability. `peak_mismatch` must override `used_gpu` even when the
 * server is (as far as `used_gpu`/`gpu_failed` can tell) healthy -- that is
 * the entire point of the cross-check in flush_audio_batch(): a server that
 * ANSWERED is not the same as a server that measured what was sent. */
static double
slang_selected_peak(bool used_gpu, bool gpu_failed, bool peak_mismatch,
		    double server_peak, double local_peak)
{
	return (used_gpu && !gpu_failed && !peak_mismatch) ? server_peak : local_peak;
}

/* A finite peak grossly above full scale (1.0) is upstream corruption -- a
 * decoder fault, an uninitialised/aliased buffer, an int reinterpreted as
 * float -- not a hot master. Auto-gain must REFUSE it: normalising a 1e12 peak
 * to target computes an enormous negative gain that scales the real mix to ~0,
 * shipping a valid-but-silent soundtrack off one garbage sample. This mirrors
 * audio_gpu.SANE_PEAK_MAX on the Python side; the C++ mirror is load-bearing
 * because rejecting the J2KA request there just makes this job fall back to its
 * own _local_peak, which carries the same huge value. Full scale is 1.0, so
 * ~60 dB of headroom is far beyond any real pre-normalise content. */
static double const SLANG_SANE_PEAK_MAX = 1.0e3;

/* ...and the symmetric floor. A peak below -60 dBFS is not quiet programme
 * material, it is silence: room tone, 24-bit dither, or a mis-mapped/empty
 * channel. MAX_BOOST_DB is finite (+20 dB since 2026-11-04), but a floor is
 * still needed on the input side: without it such a mix is boosted by the
 * full 56.5 dB the target asks for, which
 *   (a) ships the noise floor at the target level as if it were the programme,
 *       reported in the success colour because nothing was "capped"; and
 *   (b) produces a per-content gain the rest of the application cannot hold --
 *       AudioPanel's gain control is SetRange(-60, 60), so the film stores
 *       e.g. +56.5 dB while the panel displays 60.0 and one touch of that
 *       control silently changes the level.
 * -60 dBFS also keeps every applied boost inside that +-60 dB range, so a
 * gain that IS applied is always one the user can see and round-trip.
 * Refusing is the same policy the huge-peak branch above already follows:
 * leave the content gain alone and say so loudly, rather than shipping a
 * confidently-wrong soundtrack. */
static double const SLANG_SANE_PEAK_MIN = 1.0e-3;

/* The ENERGY floor behind the peak floor (mirrors audio_gpu.SANE_RMS_MIN,
 * 2026-11-04: "add audio recognition of near silence -- it shouldn't auto gain
 * the audio if near silence"). A mix can PASS the -60 dBFS peak test and still
 * be near silence: digital black with sparse clicks, a hum bucket, or one
 * mis-mapped channel. Its energy says noise floor, and any boost would ship
 * that noise at programme level. -70 dBFS RMS is the same line the Python
 * side draws (aligned with loudness.SILENCE_FLOOR_DBFS, so "not programme
 * material" means one thing across the stack); dithered 24-bit digital black
 * sits near -90 dBFS RMS and real programme of any kind sits far above -70,
 * so the threshold separates the two populations cleanly. Same policy as the
 * peak floors: refuse, leave the content gain alone, say so loudly. */
static double const SLANG_SANE_RMS_MIN = std::pow(10.0, -70.0 / 20.0);

static bool
slang_peak_is_sane(double peak)
{
	return peak >= SLANG_SANE_PEAK_MIN && peak <= SLANG_SANE_PEAK_MAX;
}

/* The peak of the mix WITHOUT slang's own previously-applied gain.
 *
 * The Player replays the mix as it stands today, which already contains
 * `prior_gain_db` from an earlier run; every judgement made about the SOURCE --
 * the sanity range above, and the normalisation target in the block before it
 * -- has to run on this quantity, not on what came off the Player. Feeding the
 * measured peak to slang_peak_is_sane() instead slid the whole range by
 * `prior`: with a +46.5 dB gain already applied, the -60 dBFS floor only fired
 * below -106.5 dBFS, so re-mapping such a film onto a room-tone channel passed
 * the check and shipped the noise at programme level. Kept here, next to the
 * range it defends and inside the marker block, so the test suite EXECUTES it
 * rather than trusting that run() converts before it compares. */
static double
slang_natural_peak(double measured_peak, double prior_gain_db)
{
	return measured_peak > 0
		? measured_peak * std::pow(10.0, -prior_gain_db / 20.0)
		: measured_peak;
}

/** Whether the server's cumulative peak and the local ground-truth peak agree.
 *
 *  Equal values agree, obviously.  The second clause is flush-to-zero: GPU
 *  fp32 usually runs with denormals flushed, so a batch whose true peak is
 *  DENORMAL (below FLT_MIN ~ 1.2e-38, i.e. under -382 dBFS) measures exactly
 *  0.0 on the GPU while the local accumulator holds the exact denormal value,
 *  and a literal != would trip the sticky mismatch on garbage-in-nothing-out
 *  arithmetic.  int24-decoded audio cannot get here at all (its LSB is 2^-23,
 *  seven orders of magnitude above FLT_MIN); only a float32 source carrying
 *  subnormal samples can, and such a mix refuses auto-gain on the -60 dBFS
 *  floor whichever value is used.  "Both below FLT_MIN" therefore cannot mask
 *  a real measurement fault: anything material is >= FLT_MIN, where the exact
 *  equality still applies.  NaN agrees with nothing (NaN == x and NaN < c are
 *  both false), so this keeps the sticky check's teeth.
 *
 *  (Standalone compilation needs <limits>; the slicing test harness includes
 *  it for this block, as it already does <cstdio>/<cmath>.) */
static bool
slang_peaks_agree(double server_peak, double local_peak)
{
	if (server_peak == local_peak) {
		return true;
	}
	float const flt_min = std::numeric_limits<float>::min();
	return server_peak < flt_min && local_peak < flt_min;
}

/* SLANG_PEAK_SOURCE_END */

/* Overall (energy-summed across channels) NATURAL RMS from the local
 * accumulators. The local accumulators run unconditionally over every sample
 * the Player produced, so this is available whichever peak source was
 * trusted; sumsq reduction is last-ulp accurate and the floor above is a
 * 40 dB-wide gate, so ulps are irrelevant here. `prior` is backed out exactly
 * as finish_channel_stats() does for the per-channel figures, so the floor
 * tests the SOURCE, not the mix with slang's own previous gain still baked
 * in (the same natural-vs-measured distinction the peak floors make).
 *
 * Kept OUTSIDE the SLANG_PEAK_SOURCE block on purpose: that block is sliced
 * out and compiled standalone with -Werror=unused-function, so it may only
 * hold functions its test executes; this helper belongs to the energy floor,
 * not to peak-source selection, and is executed (against the Python engine,
 * on identical inputs) by tests/test_cross_language_conformance.py. */
static double
slang_natural_overall_rms(std::vector<double> const& sumsq, double frames,
			  double prior_gain_db)
{
	if (sumsq.empty() || frames <= 0) {
		return 0.0;
	}
	double total = 0;
	for (auto s: sumsq) {
		total += s;
	}
	return std::sqrt(total / frames) * std::pow(10.0, -prior_gain_db / 20.0);
}

#if BOOST_VERSION >= 106100
using namespace boost::placeholders;
#endif


/* The socket this job talks to.
 *
 * Same precedence as J2KEncoder::encode() (j2k_encoder.cc): the
 * DCPOMATIC_SLANG_SOCKET environment variable wins over the saved config, and a
 * multi-GPU comma-separated list resolves to its FIRST socket. The two halves of
 * one pipeline must not be able to talk to different servers — before this the
 * audio pre-pass ignored the env var while the encoder honoured it. The audio
 * analysis is one accumulating session, so it must live on one server. */
static std::string
slang_audio_socket()
{
	char const* env = getenv("DCPOMATIC_SLANG_SOCKET");
	std::string s = env ? env : Config::instance()->slang().socket;
	auto const comma = s.find(',');
	if (comma != std::string::npos) {
		s = s.substr(0, comma);
	}
	if (s.empty()) {
		s = "/tmp/j2k_frames.sock";
	}
	return s;
}


SlangAudioAnalyseJob::SlangAudioAnalyseJob(shared_ptr<const Film> film)
	: Job()
	, _film(film)
	, _client(new SlangFrameClient(slang_audio_socket()))
{
	/* Job::cancel() interrupts and JOINS this thread from the UI thread; the
	 * client polls this between 200 ms socket waits so cancelling cannot
	 * freeze the application on a wedged server. */
	_client->set_interrupt_check([] {
		return boost::this_thread::interruption_requested();
	});
}


SlangAudioAnalyseJob::~SlangAudioAnalyseJob()
{
	stop_thread();
}


string
SlangAudioAnalyseJob::name() const
{
	return _("Analysing audio on the GPU");
}


string
SlangAudioAnalyseJob::json_name() const
{
	return N_("slang_analyse_audio");
}


void
SlangAudioAnalyseJob::analyse(shared_ptr<const AudioBuffers> b, DCPTime time)
{
	auto const channels = b->channels();
	auto const frames = b->frames();
	if (channels == 0 || frames == 0) {
		return;
	}

	/* Local peak: the fallback when the server is unreachable, AND the
	 * ground-truth cross-check when it isn't -- the wire carries float32 of
	 * the same samples, so the two are expected to agree EXACTLY (mirrors
	 * audio_gpu.py's proven GPU==CPU peak guarantee). flush_audio_batch()
	 * below actually performs that comparison on every batch; this used to be
	 * computed and never checked against anything -- an ACK ("the server
	 * answered") standing in for verification ("the server measured what we
	 * sent"), the same gap the coder-switch incident found in J2KO. */
	/* Per-channel peak/RMS accumulate alongside, for the simplified UI's
	 * audio-pipeline meters. Kept in the same loop (and _local_peak updated by
	 * the identical comparison it always was) so the cross-check above stays
	 * bit-for-bit the quantity it has always compared. */
	if (static_cast<int>(_local_channel_peak.size()) < channels) {
		_local_channel_peak.resize(channels, 0);
		_local_channel_sumsq.resize(channels, 0);
	}
	for (int c = 0; c < channels; ++c) {
		auto const* d = b->data()[c];
		auto channel_peak = _local_channel_peak[c];
		auto channel_sumsq = _local_channel_sumsq[c];
		for (int i = 0; i < frames; ++i) {
			auto const a = std::fabs(d[i]);
			if (!std::isfinite(a)) {
				/* A NaN trips none of the comparisons below (every
				 * comparison against it is false) but squares straight
				 * into the RMS accumulators; an Inf would put Inf into
				 * the peak. Flag it and let run() refuse: a
				 * measurement over a non-finite mix is meaningless
				 * (the server side rejects such blocks outright, in
				 * audio_gpu._reject_bad_samples). */
				_local_nonfinite = true;
			}
			if (a > _local_peak) {
				_local_peak = a;
			}
			if (a > channel_peak) {
				channel_peak = a;
			}
			channel_sumsq += static_cast<double>(d[i]) * static_cast<double>(d[i]);
		}
		_local_channel_peak[c] = channel_peak;
		_local_channel_sumsq[c] = channel_sumsq;
	}
	_local_frames += frames;

	if (!_gpu_failed) {
		/* A channel-count change between callbacks means the samples already
		 * in the batch were interleaved at a DIFFERENT stride. Flush them at
		 * their own stride before appending; the old code used the CURRENT
		 * callback's `channels` for the whole buffer and then recovered the
		 * count by division, silently re-interpreting the earlier audio. */
		if (_batch_frames > 0 && channels != _batch_channels) {
			flush_audio_batch();
		}
		if (!_gpu_failed) {
			if (_batch_frames == 0) {
				_batch_channels = channels;
			}
			auto const stride = static_cast<size_t>(_batch_channels);
			auto const base = static_cast<size_t>(_batch_frames) * stride;
			_batch.resize(base + static_cast<size_t>(frames) * stride);
			for (int c = 0; c < channels; ++c) {
				auto const* d = b->data()[c];
				for (int i = 0; i < frames; ++i) {
					_batch[base + static_cast<size_t>(i) * stride + c] = d[i];
				}
			}
			_batch_frames += frames;
			if (_batch_frames >= static_cast<int64_t>(AUDIO_BATCH_SECONDS) * _film->audio_frame_rate()) {
				flush_audio_batch();
			}
		}
	}

	set_progress(time.get() / static_cast<double>(std::max<int64_t>(1, _film->length().get())), false);
}


/** Send whatever audio has accumulated in _batch to the GPU as one J2KA
 *  request. Fewer, larger dispatches than one-per-callback; the peak is exact
 *  regardless of how the stream is partitioned. */
void
SlangAudioAnalyseJob::flush_audio_batch()
{
	if (_gpu_failed || _batch_frames == 0) {
		if (_batch_frames == 0) {
			_batch_channels = 0;
		}
		return;
	}
	auto const channels = _batch_channels;
	if (channels <= 0 ||
	    _batch.size() != static_cast<size_t>(_batch_frames) * channels) {
		/* Internal invariant: the batch is one stride by construction (a
		 * channel change flushes above). Never send a buffer whose layout
		 * cannot be stated — fall back to the local accumulators instead. */
		LOG_ERROR(N_("Slang audio analysis: batch stride is inconsistent "
			     "({} samples, {} frames, {} channels); measuring locally"),
			  _batch.size(), _batch_frames, channels);
		_gpu_failed = true;
		_used_gpu = false;
		_batch.clear();
		_batch_frames = 0;
		_batch_channels = 0;
		return;
	}
	SlangFrameClient::AudioStats stats;
	std::vector<uint8_t> err;
	auto const rc = _client->analyze_audio(
		_batch.data(), static_cast<uint32_t>(_batch_frames), channels,
		_film->audio_frame_rate(), _seq++, stats, err);
	if (rc == 0) {
		_server_peak = stats.overall_peak();
		_server_channel_peak = stats.peak;
		_server_channel_sumsq = stats.sumsq;
		_server_frames = stats.frames;
		_used_gpu = true;
		/* Ground-truth check: _local_peak was updated over exactly the
		 * samples just flushed (and nothing more -- analyse() updates it and
		 * appends to _batch from the same callback, and this flush runs
		 * synchronously before the next callback can add anything past what
		 * was just sent), so the two are cumulative peaks over the identical
		 * sample set and must match bit-for-bit.  A mismatch is only possible
		 * if the server is not actually measuring what this connection sent
		 * it -- exactly the failure an ACK cannot rule out.  Sticky: once
		 * caught, stop trusting this run's server peak even if a later batch
		 * happens to agree again.  slang_peaks_agree() makes the one innocent
		 * divergence -- the GPU flushing a denormal-only batch to zero -- not
		 * a mismatch. */
		if (!slang_peaks_agree(_server_peak, _local_peak)) {
			LOG_GENERAL(N_("Slang audio analysis: server/local peak MISMATCH "
				       "({} vs {}) -- the GPU path is not measuring the "
				       "samples this connection sent; the server's peak is "
				       "no longer trusted for the rest of this run"),
				    _server_peak, _local_peak);
			_peak_mismatch = true;
		}
	} else {
		LOG_GENERAL(N_("Slang audio analysis: server unavailable ({}); measuring locally"),
			    rc > 0 ? string(reinterpret_cast<char const*>(err.data()), err.size()) : "transport error");
		_gpu_failed = true;
		_used_gpu = false;
	}
	_batch.clear();
	_batch_frames = 0;
	_batch_channels = 0;
}


void
SlangAudioAnalyseJob::run()
{
	bool has_any_audio = false;
	for (auto c: _film->content()) {
		if (c->audio) {
			has_any_audio = true;
			break;
		}
	}

	/* Idempotency short-circuit: if the natural mix is byte-for-byte the same
	 * as when we last normalised it, the gain already applied is still correct
	 * — skip the whole (expensive) audio replay. Guarded on a prior run having
	 * happened (slang_auto_gain_db != 0 OR a stored digest), so the first-ever
	 * analysis always runs. */
	auto const digest = mix_digest(_film);
	if (has_any_audio && !_film->slang_audio_digest().empty()
	    && digest == _film->slang_audio_digest()) {
		_cache_hit = true;
		_gain_applied_db = 0;
		set_progress(1);
		set_state(FINISHED_OK);
		return;
	}

	auto player = make_shared<Player>(_film, _film->playlist(), false);
	player->set_ignore_video();
	player->set_ignore_text();
	player->set_fast();
	player->set_play_referenced();
	player->Audio.connect(bind(&SlangAudioAnalyseJob::analyse, this, _1, _2));

	if (has_any_audio) {
		while (!player->pass()) {}
		flush_audio_batch();                 /* the last partial batch */
	}

	auto const peak = slang_selected_peak(_used_gpu, _gpu_failed, _peak_mismatch,
					      _server_peak, _local_peak);

	/* Read once, BEFORE the branch further down overwrites it via
	 * set_slang_auto_gain: everything below -- the sanity range, the gain maths
	 * and the per-channel stats -- describes the *natural* mix, i.e. with
	 * slang's own previously-applied contribution backed out. */
	double const prior = _film->slang_auto_gain_db();

	/* The sanity range is a statement about the SOURCE, so it has to be tested
	 * against the natural peak -- the same quantity slang_auto_gain_absolute_db()
	 * is fed -- not against what came off the Player.
	 *
	 * `peak` is the mix as it plays TODAY, which already contains `prior`.
	 * Testing that instead slid the floor to (-60 - prior) dBFS and the ceiling
	 * to (+60 - prior), so once any positive gain had been applied the floor
	 * stopped firing: a film normalised at -50 dBFS (prior +46.5) and then
	 * re-mapped onto a -90 dBFS room-tone channel measured -43.5 dBFS, passed as
	 * sane, and shipped the room tone at -3.5 dBFS with a +86.5 dB content gain
	 * -- past both ends of AudioPanel's SetRange(-60, 60), so one touch of that
	 * control would then silently drop 26 dB.  Symmetric at the top: a large
	 * prior REDUCTION could hide a corrupt sample under the ceiling.
	 */
	auto const natural = slang_natural_peak(peak, prior);

	if (natural > 0 && !slang_peak_is_sane(natural)) {
		/* Out of range in either direction (see slang_peak_is_sane): refuse to
		 * apply auto-gain. Too high is corruption, not a hot master, and an
		 * enormous reduction would silence the whole film; too low is silence
		 * or a noise floor, and an enormous boost would ship that noise floor
		 * at programme level. Leave the content gain untouched and make it LOUD
		 * in the log rather than shipping a confidently-wrong soundtrack. */
		if (natural > SLANG_SANE_PEAK_MAX) {
			LOG_GENERAL(N_("Slang audio analysis: natural peak {} is far above full scale "
				       "-- a grossly-out-of-range sample (source/decode "
				       "corruption); NOT applying auto-gain, which would "
				       "silence the soundtrack. Fix the source and re-run."),
				    natural);
		} else {
			LOG_GENERAL(N_("Slang audio analysis: natural peak {} dBFS is below the -60 dBFS "
				       "floor -- the mix is silence or a noise floor, not "
				       "programme material; NOT applying auto-gain, which would "
				       "boost that noise to the target level. Check the audio "
				       "mapping and the source, then re-run."),
				    20 * std::log10(natural));
		}
		_peak_dbfs = 20 * std::log10(natural);
		_gain_applied_db = 0;
		_refused_out_of_range = true;
		set_progress(1);
		set_state(FINISHED_OK);
		return;
	}

	/* A non-finite sample seen by the LOCAL accumulator, which runs over every
	 * sample regardless of server reachability -- so this fires whichever side
	 * measured (on the server path the batch is rejected outright by
	 * audio_gpu._reject_bad_samples and the run has already fallen back to
	 * local). An Inf sample put Inf into the peak and was refused by the range
	 * block above; a NaN is quieter: it leaves the peak comparisons cold and
	 * poisons the sum-of-squares, so peak, RMS and every per-channel figure
	 * would report confidently-wrong numbers derived from garbage. Same policy
	 * as the range floors: leave the gain alone, say so loudly. */
	if (_local_nonfinite) {
		LOG_GENERAL_NC(N_("Slang audio analysis: a non-finite (NaN/Inf) audio sample was "
				  "seen -- source or decode corruption, not a mix level; NOT "
				  "applying auto-gain. Fix the source and re-run."));
		_gain_applied_db = 0;
		_peak_dbfs = std::numeric_limits<double>::quiet_NaN();
		_refused_out_of_range = true;
		set_progress(1);
		set_state(FINISHED_OK);
		return;
	}

	/* The ENERGY floor behind the peak floor (SLANG_SANE_RMS_MIN): a mix can
	 * pass the -60 dBFS PEAK test and still be near silence -- digital black
	 * with a few sparse clicks, a hum bucket on an otherwise empty bed, one
	 * mis-mapped channel carrying nothing while the rest is empty. Peak
	 * normalisation cannot tell that from quiet programme (the clicks set the
	 * peak; the void between them does not exist to it); the mix's energy can,
	 * and it says noise floor. Judged on the NATURAL mix (prior backed out), so
	 * a film this job itself previously boosted is tested on its source, not on
	 * our own amplification of its noise. Same treatment as the range floors:
	 * refuse, leave the content gain alone. */
	auto const natural_rms = slang_natural_overall_rms(
		_local_channel_sumsq, static_cast<double>(_local_frames), prior);
	if (natural_rms > 0 && natural_rms < SLANG_SANE_RMS_MIN) {
		LOG_GENERAL(N_("Slang audio analysis: natural overall RMS {} dBFS is below the "
			       "-70 dBFS energy floor -- near silence (sparse clicks or hum "
			       "on a silent bed), not programme material; NOT applying "
			       "auto-gain, which would ship that noise at the target level. "
			       "Check the audio mapping and the source, then re-run."),
			    20 * std::log10(natural_rms));
		_peak_dbfs = 20 * std::log10(natural);
		_gain_applied_db = 0;
		_refused_near_silence = true;
		set_progress(1);
		set_state(FINISHED_OK);
		return;
	}
	/* Re-check for audio content rather than trusting the sample taken at the
	 * top of run(): the user can remove the last audio content while the replay
	 * is going.  Film::slang_forget_auto_gain_if_no_audio() cancels us when that
	 * happens, but only up to the last interruption point, and recording a gain
	 * + digest for a mix that no longer exists is exactly what that function
	 * clears -- the next analysis would then back out a contribution nothing
	 * carries and misreport the natural peak by that many dB.
	 */
	bool still_has_audio = false;
	for (auto c: _film->content()) {
		if (c->audio) {
			still_has_audio = true;
			break;
		}
	}
	if (has_any_audio && !still_has_audio) {
		LOG_GENERAL_NC(N_("Slang audio analysis: the audio content went away mid-run; "
				  "discarding the measurement rather than recording a gain "
				  "for a mix that no longer exists."));
		_gain_applied_db = 0;
		_content_went_away = true;
		set_progress(1);
		set_state(FINISHED_OK);
		return;
	}

	if (peak > 0) {
		/* Absolute (idempotent) apply: back out the contribution slang itself
		 * already baked into the measured mix, then normalise the *natural*
		 * peak to the target and apply only the difference vs what is already
		 * applied. A no-change re-run therefore adjusts by exactly 0 dB. */
		double const measured_dbfs = 20 * std::log10(peak);
		_peak_dbfs = measured_dbfs - prior;                  /* natural peak, for reporting */
		_slang_gain_abs_db = slang_auto_gain_absolute_db(
			_peak_dbfs, TARGET_PEAK_DBFS, MAX_BOOST_DB);
		_gain_applied_db = _slang_gain_abs_db - prior;
		if (_gain_applied_db != 0) {
			for (auto c: _film->content()) {
				if (c->audio) {
					c->audio->set_gain(c->audio->gain() + _gain_applied_db);
				}
			}
		}
		const_pointer_cast<Film>(_film)->set_slang_auto_gain(_slang_gain_abs_db, digest);
	} else {
		_peak_dbfs = -std::numeric_limits<double>::infinity();
	}

	/* Per-channel levels for the simplified UI's audio pipeline. Persisted on
	 * the film so a reopened project (or a run that short-circuits on the mix
	 * digest) can still draw them. */
	finish_channel_stats(prior);
	const_pointer_cast<Film>(_film)->set_slang_audio_stats(_channel_peak, _channel_rms);

	/* Report which source the applied peak actually came from -- not just
	 * whether the server was reachable. "GPU-mismatch->local" makes a caught
	 * cross-check failure visible in the same log line an operator already
	 * checks for used_gpu(), rather than only in the WARNING a few lines up
	 * (which is easy to miss in a busy log and does not by itself say what
	 * the job then did about it). */
	char const* peak_source = !_used_gpu ? "local"
		: _peak_mismatch ? "GPU-mismatch->local" : "GPU";
	LOG_GENERAL(N_("Slang audio analysis: natural peak {} dBFS ({}), gain change {} dB"),
		    _peak_dbfs, peak_source, _gain_applied_db);

	set_progress(1);
	set_state(FINISHED_OK);
}


/** Reduce the run's accumulators to the per-channel natural peak/RMS the
 *  simplified UI draws.  The GPU's own per-channel reduction is used only when
 *  this run's server peak was trusted -- the same condition slang_selected_peak()
 *  applies to the overall peak, so a server caught not measuring what we sent
 *  cannot slip in through the per-channel door either -- and only when it
 *  describes the same number of channels the local accumulator saw.
 */
void
SlangAudioAnalyseJob::finish_channel_stats(double prior)
{
	auto const trust_server =
		_used_gpu && !_gpu_failed && !_peak_mismatch
		&& !_local_channel_peak.empty()
		&& _server_channel_peak.size() == _local_channel_peak.size()
		&& _server_channel_sumsq.size() == _local_channel_peak.size()
		&& _server_frames > 0;

	auto const& peak = trust_server ? _server_channel_peak : _local_channel_peak;
	auto const& sumsq = trust_server ? _server_channel_sumsq : _local_channel_sumsq;
	auto const frames = trust_server
		? static_cast<double>(_server_frames)
		: static_cast<double>(_local_frames);

	/* Back out slang's own contribution so the reported levels are the natural
	 * ones (matching peak_dbfs()); the UI adds the absolute gain back to show
	 * the resulting mix. */
	auto const back_out = std::pow(10.0, -prior / 20.0);

	_channel_peak.clear();
	_channel_rms.clear();
	for (size_t c = 0; c < peak.size(); ++c) {
		_channel_peak.push_back(static_cast<float>(peak[c] * back_out));
		_channel_rms.push_back(
			frames > 0 ? static_cast<float>(std::sqrt(sumsq[c] / frames) * back_out) : 0.0f
			);
	}
}


string
SlangAudioAnalyseJob::mix_digest(shared_ptr<const Film> film)
{
	double const prior = film->slang_auto_gain_db();
	string key;
	for (auto c: film->content()) {
		if (c->audio) {
			/* user gain = total gain minus slang's own (uniform) contribution,
			 * so the key is stable across auto-gain re-normalisations. */
			key += c->digest();
			key += fmt::format(":{:.4f}", c->audio->gain() - prior);
			/* Position/trim/fade/mapping/delay and the content's own frame rate
			 * all change the resulting mix (hence its peak) without touching the
			 * content digest -- fold them in so a re-trim/move/re-map/re-time
			 * invalidates the cache instead of shipping a stale (possibly
			 * clipped) gain.  delay() in particular slides one content against
			 * the others, so on any film with overlapping audio it changes which
			 * peaks coincide; active_video_frame_rate() drives the resampling
			 * that stretches a content's audio in time. */
			key += fmt::format(":pos={};ts={};te={};fi={};fo={};dly={};vfr={:.6f};map={};",
					   c->position().get(),
					   c->trim_start().get(),
					   c->trim_end().get(),
					   c->audio->fade_in().get(),
					   c->audio->fade_out().get(),
					   c->audio->delay(),
					   c->active_video_frame_rate(film),
					   c->audio->mapping().digest());
		}
	}
	auto proc = film->audio_processor();
	key += fmt::format("|proc={}|ch={}|rate={}",
			   proc ? proc->id() : string("none"),
			   film->audio_channels(), film->audio_frame_rate());
	/* The smart-centre ANGLE is config, not film state: the processor reads it
	 * at run time, so nothing above changes when the user picks Off/Soft/Hard
	 * in the Sound card -- but the mix this job measures (and so its peak and
	 * the gain it bakes in) does.  Without this term the short-circuit above
	 * would keep serving the gain measured at the old angle for ever, the
	 * exact stale-cache failure the digest exists to prevent.  Folded in only
	 * when the processor is actually attached, so films without it never
	 * re-analyse over a knob they do not use. */
	if (proc && proc->id() == "smart-center-upmixer") {
		key += fmt::format("|mixangle={}", Config::instance()->slang().mix_angle_deg);
		/* ...and so is which MATRIX the processor runs.  The id above has read
		 * "smart-center-upmixer" across every revision of it, so without this
		 * term a film analysed under an earlier matrix would keep matching
		 * this key for good.  Revision 2 is the 2026-12-28 change: mono plays
		 * from the centre alone at every angle (it used to be spread by the
		 * angle).  A mono film analysed before it holds a gain and channel
		 * levels measured on a mix with three active fronts; the new mix
		 * peaks up to 3 dB higher in C at that same gain, so the stored one
		 * must not be reused.  Bump this whenever the processor's maths
		 * change; bump dgst= below only when the set of terms changes. */
		key += "|scmatrix=2";
	}
	/* The gain POLICY, not just the mix: a stored gain is only still correct if
	 * the rule that produced it is the rule in force now. Without this, changing
	 * the target or the boost cap would be silently ignored on every project
	 * that had already been analysed -- the short-circuit above would keep
	 * returning the gain computed under the old policy, for good (the mix has
	 * not changed, so nothing else in this key ever would). */
	key += fmt::format("|target={:.4f}|maxboost={:.4f}", TARGET_PEAK_DBFS, MAX_BOOST_DB);
	/* Algorithm version of the MEASUREMENT itself, beyond the terms above:
	 * eng=2 is the 2026-11-04 revision -- finite +20 dB default cap, -60 dBFS
	 * peak floor, -70 dBFS energy floor, non-finite guard. maxboost= above
	 * already forces every film analysed under the infinite cap to re-analyse;
	 * this term is the stamp for revisions that change the analysis WITHOUT
	 * moving any term above (a floor added, a refusal added), so a stored gain
	 * is never reinterpreted by a rule it was not measured under.  Bit depth is
	 * deliberately NOT a term: the analysis measures the Player's float
	 * samples before any quantisation, so 24-bit vs anything else cannot move
	 * it. */
	key += "|eng=2";
	/* Schema version of the key itself.  Every term above is a property that
	 * changes the mix or the policy; this one changes when the SET of terms
	 * does (a term added, renamed or re-scaled), so a stored gain is never
	 * reinterpreted under a key that would still happen to match.  4 is the
	 * 2026-12-28 addition of scmatrix=; every stored gain re-analyses once. */
	key += "|dgst=4";
	return key;
}


bool
SlangAudioAnalyseJob::digest_is_current(shared_ptr<const Film> film)
{
	/* The same three conditions run() tests before its replay: audio to
	 * measure, a stored digest to compare against, and equality.  Mirroring
	 * run() here (rather than just the digest compare) is what makes the
	 * export path's skip decide exactly what the job would have decided. */
	bool has_any_audio = false;
	for (auto c: film->content()) {
		if (c->audio) {
			has_any_audio = true;
			break;
		}
	}
	if (!has_any_audio) {
		return false;
	}
	auto const digest = mix_digest(film);
	return !film->slang_audio_digest().empty() && digest == film->slang_audio_digest();
}


string
SlangAudioAnalyseJob::status() const
{
	auto s = Job::status();
	if (!finished_ok()) {
		return s;
	}

	if (_cache_hit) {
		s += _("; audio unchanged, gain already normalised");
	} else if (_refused_out_of_range) {
		/* Must not fall through to "already at target": the gain change is 0
		 * because the measurement was rejected, not because the mix was right.
		 * See the log line for which end of the range it fell off.  (A
		 * non-finite sample refusal lands here too, with a nan peak reading --
		 * the log line says which of the three causes it was.) */
		s += fmt::format(
			_("; mix peaked at {:.1f} dB, outside the usable range -- no gain applied (see log)"),
			_peak_dbfs
			);
	} else if (_refused_near_silence) {
		/* Near silence PASSES the peak floors, so the wording above would be a
		 * lie: the peak is in range, the mix's energy is not.  No number here
		 * either -- the peak is fine and quoting it would invite "that's not
		 * silence"; the RMS and the diagnosis are in the log line. */
		s += _("; near silence: overall RMS below the -70 dBFS energy floor -- "
		       "no gain applied (see log)");
	} else if (!std::isfinite(_peak_dbfs)) {
		s += _("; mix was silent, no gain applied");
	} else if (_gain_applied_db == 0) {
		s += fmt::format(_("; mix peaked at {:.1f} dB, already at target"), _peak_dbfs);
	} else {
		/* Report the ACTUAL resulting peak, not TARGET_PEAK_DBFS -- a boost
		 * capped by MAX_BOOST_DB may land short of target. The resulting peak
		 * is the natural peak plus the ABSOLUTE slang gain now in effect (not
		 * the per-run change), so it stays correct across re-runs. */
		double const peak_after = _peak_dbfs + _slang_gain_abs_db;
		bool const capped = _gain_applied_db > 0
			&& peak_after < TARGET_PEAK_DBFS - 0.05;
		s += fmt::format(
			_gain_applied_db < 0
				? _("; mix peaked at {:.1f} dB, gain reduced by {:.1f} dB to {:.1f} dB")
				: capped
					? _("; mix peaked at {:.1f} dB, gain increased by {:.1f} dB (boost capped) to {:.1f} dB")
					: _("; mix peaked at {:.1f} dB, gain increased by {:.1f} dB to {:.1f} dB"),
			_peak_dbfs, std::abs(_gain_applied_db), peak_after
			);
	}
	return s;
}

#endif
