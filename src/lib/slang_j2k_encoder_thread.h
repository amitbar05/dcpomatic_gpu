/*
    GPU (Slang/Vulkan) JPEG2000 encoder thread for DCP-o-matic.

    Drop-in sibling of OpenJPEGJ2KEncoderThread / GrokJ2KEncoderThread: a synchronous
    encoder thread whose encode() routes each frame to the external GPU encoder
    (frame_server.py) over a Unix-domain socket and returns the .j2c bytes for
    libdcp to wrap into the picture MXF.

    Place this file (+ the .cc and slang_frame_client.h) in dcpomatic/src/lib/,
    add the .cc to the wscript, and build with -DDCPOMATIC_SLANG. See README.md.
*/

#ifndef DCPOMATIC_SLANG_J2K_ENCODER_THREAD_H
#define DCPOMATIC_SLANG_J2K_ENCODER_THREAD_H


#include "colour_conversion.h"
#include "j2k_sync_encoder_thread.h"
#include <dcp/array_data.h>
#include <memory>
#include <string>
#include <vector>
#include <cstdint>


class DCPVideo;
class J2KEncoder;
class SlangFrameClient;


class SlangJ2KEncoderThread : public J2KSyncEncoderThread
{
public:
	/** @param socket_path Unix-domain socket the frame server listens on. */
	SlangJ2KEncoderThread(J2KEncoder& encoder, std::string socket_path);
	~SlangJ2KEncoderThread();

	void log_thread_start() const override;
	std::shared_ptr<dcp::ArrayData> encode(DCPVideo const& frame) override;

	/** @return seconds to back off after a server failure (the base run()
	 *  honours this so we don't hammer a dead socket). */
	int backoff() const override { return _backoff; }

private:
	std::shared_ptr<dcp::ArrayData> encode_locked(DCPVideo const& frame);
	bool maybe_send_tables(ColourConversion const& conversion);
	/** Send this connection's per-frame options. @return true when the server
	 *  has them (or is a pre-J2KO server running its own defaults, logged
	 *  loudly); false when the send failed at the transport level and the
	 *  caller must REQUEUE the frame instead of encoding it options-less. */
	bool maybe_send_options(DCPVideo const& frame);
	/** Count a transport failure and either return an empty frame (the base
	 *  run() requeues it after backoff()) or throw after ~30 consecutive
	 *  failures. Shared by the options and encode paths. */
	std::shared_ptr<dcp::ArrayData> requeue_transport_failure();
	void verify_encode_contract(std::vector<uint8_t> const& j2c, DCPVideo const& frame) const;
	/** Per-frame J2K target rate. A 3D film's video_bit_rate() is the TOTAL
	 *  rate for both eyes, but each eye is a separate frame here, so a stereo
	 *  eye is halved (mirrors dcp_video.cc's stereo flag to libdcp). 2D
	 *  (Eyes::BOTH) is returned unchanged. */
	int64_t effective_bit_rate(DCPVideo const& frame) const;

	std::unique_ptr<SlangFrameClient> _client;
	int _backoff = 0;
	std::vector<uint16_t> _xyz;     ///< reused per-frame XYZ scratch
	std::vector<uint16_t> _rgb;     ///< reused per-frame RGB48 scratch (I2)
	/* I2 (GPU convert_to_xyz offload) state: which conversion's tables the
	 * server connection currently holds, and on which client connection
	 * generation they were installed (reconnect ⇒ the server forgot them). */
	std::string _tables_id;
	uint64_t _tables_generation = 0;
	/* J2KO per-connection options (the film's bitrate/fps): resent once per
	 * connection generation, like the colour tables. Sticky off after a
	 * transport failure (a pre-J2KO server drops the connection on the unknown
	 * magic — everything still works on its startup defaults, which the
	 * per-frame size check in verify_encode_contract then arbitrates). */
	uint64_t _options_generation = 0;
	bool _options_disabled = false;
	/** consecutive J2KO transport failures; sticky-disable only after 2 so a
	 *  single transient blip doesn't permanently drop to server defaults */
	int _options_transport_failures = 0;
	bool _rgb48_disabled = false;   ///< sticky off after a server rejection
	/* T2.31 (shm frame transport) state: sticky off after any shm-request
	 * failure (an old server drops the connection on the unknown magic; a new
	 * one reports a structured segment error) — either way the socket-payload
	 * path takes over for the rest of the run. DCPOMATIC_SLANG_NO_SHM=1
	 * disables it up front (the A/B measurement switch). */
	bool _shm_disabled = false;
	/* A7: bound the base run() loop's zero-backoff requeue of a frame that
	 * fails deterministically. A structured (rc>0) encode error returns {}
	 * with backoff 0, so run() re-pops the SAME frame immediately and would
	 * spin forever. Track the last frame index that failed this way and the
	 * consecutive count, so we set a real backoff and, after a threshold of
	 * failures on the SAME index, throw (stored via encode()'s catch). */
	int _last_failed_index = -1;
	int _consecutive_failures = 0;
	/* The same bound for the OTHER failure shape: a transport error (rc<0),
	 * which is a dead socket rather than a frame the server dislikes.  It needs
	 * its own counter because it fails every index, so the per-index reset above
	 * would clear it on every frame and it would never trip.  Reset only by a
	 * frame that actually came back. */
	int _consecutive_transport_failures = 0;
};


#endif
