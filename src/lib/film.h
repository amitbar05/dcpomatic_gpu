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


/** @file  src/lib/film.h
 *  @brief A representation of some audio and video content, and details of
 *  how they should be presented in a DCP.
 */


#ifndef DCPOMATIC_FILM_H
#define DCPOMATIC_FILM_H


#include "change_signaller.h"
#include "dcp_content.h"
#include "dcp_text_track.h"
#include "dcpomatic_time.h"
#include "enum_indexed_vector.h"
#include "film_property.h"
#include "frame_rate_change.h"
#ifdef DCPOMATIC_SLANG
/* The Slang content-add jobs report back through Job::Result, and this
 * header no longer includes job.h by way of util.h (upstream, 2026-12). */
#include "job.h"
#endif
#include "named_channel.h"
#include "ratio.h"
#include "remembered_asset.h"
#include "resolution.h"
#include "signaller.h"
#include "territory_type.h"
#include "types.h"
#include "video_encoding.h"
#include <dcp/cpl_summary.h>
#include <dcp/decrypted_kdm.h>
#include <dcp/encrypted_kdm.h>
#include <dcp/file.h>
#include <dcp/key.h>
#include <dcp/language_tag.h>
#include <dcp/profile.h>
#include <dcp/rating.h>
#include <dcp/types.h>
#include <boost/filesystem.hpp>
LIBDCP_DISABLE_WARNINGS
#include <boost/signals2.hpp>
LIBDCP_ENABLE_WARNINGS
#include <inttypes.h>
#include <string>
#include <vector>


namespace xmlpp {
	class Document;
}

namespace dcpomatic {
	class Screen;
}

class AudioContent;
class AudioProcessor;
class Content;
class DCPContent;
class DCPContentType;
class Film;
class Job;
class Log;
class Playlist;
#ifdef DCPOMATIC_SLANG
class SlangBitrateProbeJob;
class SlangAudioAnalyseJob;
#endif
struct atmos_encrypted_passthrough_test;
struct recover_test_2d_encrypted;


/** @class Film
 *
 *  @brief A representation of some audio, video, subtitle and closed-caption content,
 *  and details of how they should be presented in a DCP.
 *
 *  The content of a Film is held in a Playlist (created and managed by the Film).
 */
class Film : public std::enable_shared_from_this<Film>, public Signaller
{
public:
	explicit Film(boost::optional<boost::filesystem::path> dir);
	~Film();

	Film(Film const&) = delete;
	Film& operator=(Film const&) = delete;

	boost::filesystem::path j2c_path(int, Frame, Eyes, bool) const;

	boost::filesystem::path audio_analysis_path(std::shared_ptr<const Playlist>) const;
	boost::filesystem::path subtitle_analysis_path(std::shared_ptr<const Content>) const;
	boost::filesystem::path assets_path() const;

	void send_dcp_to_tms();

	/** @return Logger.
	 *  It is safe to call this from any thread.
	 */
	std::shared_ptr<Log> log() const {
		return _log;
	}

	boost::filesystem::path file(boost::filesystem::path f) const;
	boost::filesystem::path dir(boost::filesystem::path d, bool create = true) const;

	void use_template(boost::optional<std::string> name);
	std::list<std::string> read_metadata(boost::optional<boost::filesystem::path> path = boost::optional<boost::filesystem::path>());
	void write_metadata();
	void write_metadata(boost::filesystem::path path) const;
	void write_template(boost::filesystem::path path) const;
	std::shared_ptr<xmlpp::Document> metadata(bool with_content_paths = true) const;

	void copy_from(std::shared_ptr<const Film> film, std::function<void (float)> set_progress);

	std::string isdcf_name(bool if_created_now) const;
	std::string dcp_name(bool if_created_now = false) const;

	/** @return true if our state has changed since we last saved it */
	bool dirty() const {
		return _dirty;
	}

	dcp::Size full_frame() const;
	dcp::Size frame_size() const;
	dcp::Size active_area() const;

	std::vector<dcp::CPLSummary> cpls() const;

	std::list<DCPTextTrack> closed_text_tracks() const;

	uint64_t required_disk_space() const;
	bool should_be_enough_disk_space(double& required, double& available) const;

	bool has_sign_language_video_channel() const;

	/* Proxies for some Playlist methods */

	ContentList content() const;
	dcpomatic::DCPTime length() const;
	int best_video_frame_rate() const;
	FrameRateChange active_frame_rate_change(dcpomatic::DCPTime) const;
	std::pair<double, double> speed_up_range(int dcp_frame_rate) const;

	dcp::DecryptedKDM make_kdm(boost::filesystem::path cpl_file, dcp::LocalTime from, dcp::LocalTime until) const;

	int state_version() const {
		return _state_version;
	}

	std::vector<NamedChannel> audio_output_channel_names() const;
	std::string audio_output_name() const;

	void repeat_content(ContentList, int);

	std::shared_ptr<const Playlist> playlist() const {
		return _playlist;
	}

	std::vector<dcpomatic::DCPTimePeriod> reels() const;
	std::vector<dcpomatic::DCPTime> required_reel_boundaries() const;

	/** @return List of channel indicies that are mapped to the DCP.  This takes the
	 *  value of audio_channels() into account, so even if a channel above audio_channels()
	 *  is mapped it will not be returned here.
	 */
	std::list<int> mapped_audio_channels() const;

	boost::optional<dcp::LanguageTag> audio_language() const {
		return _audio_language;
	}

	/** @param burnt_in If non-null, filled with true if all open subtitles/captions are burnt in, otherwise false.
	 *  @param caption If non-null, filled with true if the first returned language is a caption rather than a subtitle.
	 *  @return Pair containing the main open subtitle/caption language, and additional languages
	 */
	std::pair<boost::optional<dcp::LanguageTag>, std::vector<dcp::LanguageTag>> open_text_languages(
		bool* burnt_in = nullptr, bool* caption = nullptr
	) const;
	/** @param caption If non-null, filled with true if the first returned language is a caption rather than a subtitle.
	 *  @return All closed subtitle/caption languages in the film.
	 */
	std::vector<dcp::LanguageTag> closed_text_languages(bool* caption = nullptr) const;

	std::string content_summary(dcpomatic::DCPTimePeriod period) const;

	/** @return Content whose video this film is referring to */
	std::vector<std::shared_ptr<DCPContent>> dcp_video_references() const;
	/** @return Content whose audio this film is referring to */
	std::vector<std::shared_ptr<DCPContent>> dcp_audio_references() const;
	bool contains_atmos_content() const;

	bool last_written_by_git() const;
	bool last_written_by_earlier_than(int major, int minor, int micro) const;

	/* GET */

	boost::optional<boost::filesystem::path> directory() const {
		return _directory;
	}

	std::string name() const {
		return _name;
	}

	bool use_isdcf_name() const {
		return _use_isdcf_name;
	}

	DCPContentType const * dcp_content_type() const {
		return _dcp_content_type;
	}

	Ratio const& container() const {
		return _container;
	}

	Resolution resolution() const {
		return _resolution;
	}

	bool encrypted() const {
		return _encrypt_picture || _encrypt_sound || _encrypt_text;
	}

	bool encrypt_picture() const {
		return _encrypt_picture;
	}

	bool encrypt_sound() const {
		return _encrypt_sound;
	}

	bool encrypt_text() const {
		return _encrypt_text;
	}

	dcp::Key key() const {
		return _key;
	}

	int video_bit_rate(VideoEncoding encoding) const {
		return _video_bit_rate[encoding];
	}

	/** @return The frame rate of the DCP */
	int video_frame_rate() const {
		return _video_frame_rate;
	}

	int audio_channels() const {
		return _audio_channels;
	}

#ifdef DCPOMATIC_SLANG
	/** @return the uniform gain (dB) the Slang auto-gain pre-pass currently
	 *  has baked into every audio content, so a re-run can back it out and
	 *  apply an ABSOLUTE correction instead of accumulating (idempotent). */
	double slang_auto_gain_db() const {
		boost::mutex::scoped_lock lm(_slang_audio_mutex);
		return _slang_auto_gain_db;
	}
	/** Record the Slang auto-gain contribution (+ the audio-mix digest it was
	 *  computed for). Called by SlangAudioAnalyseJob after it applies gain. */
	void set_slang_auto_gain(double db, std::string digest);
	std::string slang_audio_digest() const {
		boost::mutex::scoped_lock lm(_slang_audio_mutex);
		return _slang_audio_digest;
	}
	/** @return per-DCP-channel NATURAL (pre-auto-gain) sample peak measured by
	 *  the last GPU audio analysis, linear; empty if never analysed. */
	std::vector<float> slang_audio_channel_peak() const {
		boost::mutex::scoped_lock lm(_slang_audio_mutex);
		return _slang_audio_channel_peak;
	}
	/** @return per-DCP-channel NATURAL (pre-auto-gain) RMS, linear; empty if
	 *  never analysed. */
	std::vector<float> slang_audio_channel_rms() const {
		boost::mutex::scoped_lock lm(_slang_audio_mutex);
		return _slang_audio_channel_rms;
	}
	void set_slang_audio_stats(std::vector<float> peak, std::vector<float> rms);
	/** Move a mono source still mapped to the smart-centre upmixer's L/R legs
	 *  onto its own leg, so an already-analysed project gets centre-only mono.
	 *  Idempotent, and only rewrites the exact pre-2026-07-25 default.
	 *  Public because the export path runs it before measuring the mix.
	 *  @return true if a mapping was actually changed -- in which case the mix
	 *  has changed and its measured peak is stale. */
	bool migrate_smart_center_mono_mapping();
	/** Retire an auto-installed smart-centre upmixer once the film's content has
	 *  outgrown it (any stream with more than two channels).
	 *
	 *  The upmixer DERIVES a centre from a mono/stereo pair; a source that has a
	 *  discrete centre needs nothing derived, and leaving it in place silently
	 *  destroys channels -- its mapping default routes only L and R, so a 5.1
	 *  master's C, LFE, Ls and Rs never reach the DCP.  Only ever removes the one
	 *  this code installed by itself, never a processor the user or a template
	 *  chose, and only once (the "offered" flag stays set).
	 *
	 *  Public and separate from maybe_smart_center_upmix() because both routes
	 *  that can install the processor -- content import and Jobs -> Make DCP
	 *  using GPU -- must also be able to retire it, and the export route is not
	 *  gated on the simplified interface.
	 *  @return true if the processor was removed. */
	bool maybe_retire_smart_center_upmix();
	/** Kick off the GPU audio analysis + auto-gain pre-pass for the film's
	 *  current content.  Called automatically when content is added; also
	 *  callable from the UI after it changes something the mix depends on (the
	 *  simplified interface does this when it selects the smart-centre upmix),
	 *  which supersedes any in-flight run rather than racing it. */
	void maybe_analyse_audio_gain();
	/** The content-add-time gain job while it still exists (finished or not —
	 *  the caller checks), so the GPU-export path can WAIT for it instead of
	 *  scheduling a duplicate: a second job cannot take the digest
	 *  short-circuit (the first has not stored its digest yet) and would
	 *  replay the whole mix a second time, showing the user an "Analysing
	 *  audio" pass they have already sat through. */
	std::shared_ptr<SlangAudioAnalyseJob> running_slang_audio_gain_job() const {
		return _slang_audio_gain_job.lock();
	}
	/** Whether an examine job was started by this film's
	 *  examine_and_add_content().  The Slang simple screen walks
	 *  JobManager::get() and asks this to tell its own film's jobs from
	 *  another window's, which Job::film() used to answer before upstream
	 *  2.19 made Job film-less. */
	bool started_examine_job(std::shared_ptr<const Job> job);
#endif

	bool three_d() const {
		return _three_d;
	}

	bool sequence() const {
		return _sequence;
	}

	bool interop() const {
		return _interop;
	}

	VideoEncoding video_encoding() const {
		return _video_encoding;
	}

	dcp::Profile smpte_profile() const {
		return _smpte_profile;
	}

	AudioProcessor const * audio_processor() const {
		return _audio_processor;
	}

	ReelType reel_type() const {
		return _reel_type;
	}

	int64_t reel_length() const {
		return _reel_length;
	}

	std::vector<dcpomatic::DCPTime> custom_reel_boundaries() const {
		return _custom_reel_boundaries;
	}

	std::string context_id() const {
		return _context_id;
	}

	enum class ReuseBehaviour {
		RE_ENCODE, ///< decode and re-encode J2K data, then put in a MXF
		RE_WRAP,   ///< keep the old J2K data but re-wrap it in a new MXF
		COPY,      ///< copy assets where possible, otherwise re-wrap
	};

	ReuseBehaviour reuse_behaviour() const {
		return _reuse_behaviour;
	}

	typedef std::map<dcp::Marker, dcpomatic::DCPTime> Markers;

	boost::optional<dcpomatic::DCPTime> marker(dcp::Marker type) const;
	Markers markers() const {
		return _markers;
	}

	std::vector<dcp::Rating> ratings() const {
		return _ratings;
	}

	std::vector<std::string> content_versions() const {
		return _content_versions;
	}

	dcp::LanguageTag name_language() const {
		return _name_language;
	}

	TerritoryType territory_type() const {
		return _territory_type;
	}

	boost::optional<dcp::LanguageTag::RegionSubtag> release_territory() const {
		return _release_territory;
	}

	boost::optional<dcp::LanguageTag> sign_language_video_language() const {
		return _sign_language_video_language;
	}

	int version_number() const {
		return _version_number;
	}

	dcp::Status status() const {
		return _status;
	}

	boost::optional<std::string> chain() const {
		return _chain;
	}

	boost::optional<std::string> distributor() const {
		return _distributor;
	}

	boost::optional<std::string> facility() const {
		return _facility;
	}

	boost::optional<std::string> studio() const {
		return _studio;
	}

	bool temp_version() const {
		return _temp_version;
	}

	bool pre_release() const {
		return _pre_release;
	}

	bool red_band() const {
		return _red_band;
	}

	bool two_d_version_of_three_d() const {
		return _two_d_version_of_three_d;
	}

	boost::optional<dcp::Luminance> luminance() const {
		return _luminance;
	}

	/* @return FullContentTitleText that the user explicitly requested
	 * in the metadata configuration.
	 */
	boost::optional<std::string> full_content_title_text() const {
		return _full_content_title_text;
	}

	boost::gregorian::date isdcf_date() const {
		return _isdcf_date;
	}

	int audio_frame_rate() const {
		return _audio_frame_rate;
	}

	/* SET */

	void set_directory(boost::filesystem::path);
	void set_name(std::string);
	void set_use_isdcf_name(bool);
	void examine_and_add_content(std::vector<std::shared_ptr<Content>> const& content, bool disable_audio_analysis = false);
	void add_content(std::vector<std::shared_ptr<Content>> const& content);
	void remove_content(std::shared_ptr<Content>);
	void remove_content(ContentList);
	void move_content_earlier(std::shared_ptr<Content>);
	void move_content_later(std::shared_ptr<Content>);
	void set_dcp_content_type(DCPContentType const *);
	void set_container(Ratio c, bool user_explicit = true);
	void set_resolution(Resolution, bool user_explicit = true);
	void set_encrypt_picture(bool);
	void set_encrypt_sound(bool);
	void set_encrypt_text(bool);
	void set_video_bit_rate(VideoEncoding encoding, int64_t);
	void set_video_frame_rate(int rate, bool user_explicit = true);
	void set_audio_channels(int);
	void set_three_d(bool);
	void set_isdcf_date_today();
	void set_isdcf_date(boost::gregorian::date);
	void set_sequence(bool);
	void set_interop(bool interop, bool user_explicit = true);
	void set_video_encoding(VideoEncoding encoding);
	void set_smpte_profile(dcp::Profile profile);
	void set_audio_processor(AudioProcessor const * processor);
	void set_reel_type(ReelType);
	void set_reel_length(int64_t);
	void set_custom_reel_boundaries(std::vector<dcpomatic::DCPTime> boundaries);
	void set_reuse_behaviour(ReuseBehaviour behaviour);
	void set_marker(dcp::Marker type, dcpomatic::DCPTime time);
	void unset_marker(dcp::Marker type);
	void clear_markers();
	void set_ratings(std::vector<dcp::Rating> r);
	void set_content_versions(std::vector<std::string> v);
	void set_name_language(dcp::LanguageTag lang);
	void set_territory_type(TerritoryType type);
	void set_release_territory(boost::optional<dcp::LanguageTag::RegionSubtag> region = boost::none);
	void set_sign_language_video_language(boost::optional<dcp::LanguageTag> tag);
	void set_version_number(int v);
	void set_status(dcp::Status s);
	void set_chain(boost::optional<std::string> c = boost::none);
	void set_facility(boost::optional<std::string> f = boost::none);
	void set_studio(boost::optional<std::string> s = boost::none);
	void set_temp_version(bool t);
	void set_pre_release(bool p);
	void set_red_band(bool r);
	void set_two_d_version_of_three_d(bool t);
	void set_distributor(boost::optional<std::string> d = boost::none);
	void set_luminance(boost::optional<dcp::Luminance> l = boost::none);
	void set_full_content_title_text(boost::optional<std::string> t = boost::none);
	void set_audio_language(boost::optional<dcp::LanguageTag> language);
	void set_audio_frame_rate(int rate);

	void add_ffoc_lfoc(Markers& markers) const;

	/** @return Reel types that are allowed given the current state of the film */
	std::vector<ReelType> possible_reel_types() const;

	void set_ui_state(std::string key, std::string value);
	boost::optional<std::string> ui_state(std::string key) const;
	void read_ui_state();

	std::vector<RememberedAsset> read_remembered_assets() const;
	void write_remembered_assets(std::vector<RememberedAsset> const& assets) const;
	std::string video_identifier() const;

	std::vector<DCPAsset> reusable_dcp_assets() const;

	boost::filesystem::path info_file(dcpomatic::DCPTimePeriod p) const;

	/** Emitted when some property has of the Film is about to change or has changed */
	mutable boost::signals2::signal<void (ChangeType, FilmProperty)> Change;

	/** Emitted when some property of our content has changed */
	mutable boost::signals2::signal<void (ChangeType, int, bool)> ContentChange;

	/** Emitted when the film's length might have changed; this is not like a normal
	    property as its value is derived from the playlist, so it has its own signal.
	*/
	mutable boost::signals2::signal<void ()> LengthChange;

	boost::signals2::signal<void (bool)> DirtyChange;

	/** Emitted when we have something important to tell the user */
	boost::signals2::signal<void (std::string)> Message;

	/** Current version number of the state file */
	static int const current_state_version;

private:
	friend struct ::atmos_encrypted_passthrough_test;
	friend struct paths_test;
	friend struct ::recover_test_2d_encrypted;
	template <class, class> friend class ChangeSignalDespatcher;

	void signal_change(ChangeType, FilmProperty);
	void signal_change(ChangeType, int);
	void playlist_change(ChangeType);
	void playlist_order_changed();
	void playlist_content_change(ChangeType type, int, bool frequent);
	void playlist_length_change();
	void maybe_add_content(std::weak_ptr<Job>, std::vector<std::weak_ptr<Content>> const& weak_content, bool disable_audio_analysis);
	void audio_analysis_finished();
#ifdef DCPOMATIC_SLANG
	void maybe_match_source_bitrate();
	void maybe_smart_center_upmix();
	void slang_bitrate_probe_finished(Job::Result result, std::weak_ptr<SlangBitrateProbeJob> weak_job);
	void slang_audio_gain_finished(Job::Result result, std::weak_ptr<SlangAudioAnalyseJob> weak_job);
#endif
	void check_settings_consistency();
	void maybe_set_container_and_resolution();
	/** The least audio channel count the film's current state can carry: the
	 *  audio processor's output floor (the smart-centre upmixer needs a
	 *  discrete Centre slot at index 2 for its mono leg) and 14 for ATMOS
	 *  content, evened up.  Mirrors DCPPanel::minimum_allowed_audio_channels(),
	 *  which enforces the same rule in the UI; this is the model-level floor
	 *  for the paths that bypass the panel -- the CLI's --channels flag and
	 *  the film file's read path.  Below it, content mapped past the end of
	 *  the buffer (a mono source on the upmixer's MONO_INPUT leg) has nowhere
	 *  to arrive and is silently lost from the mix. */
	int minimum_audio_channels() const;
	void maybe_set_interop();
	void set_dirty(bool dirty);
	void write_ui_state() const;
	void check_reel_boundaries_for_atmos();

	/** Log to write to */
	std::shared_ptr<Log> _log;
	std::shared_ptr<Playlist> _playlist;

	/** Complete path to directory containing the film metadata;
	 *  must not be relative.
	 */
	boost::optional<boost::filesystem::path> _directory;

	struct LastWrittenBy
	{
		std::string version;
		std::string git;
	};

	boost::optional<LastWrittenBy> _last_written_by;

	/** Name for DCP-o-matic */
	std::string _name;
	/** True if a auto-generated ISDCF-compliant name should be used for our DCP */
	bool _use_isdcf_name;
	/** The type of content that this Film represents (feature, trailer etc.) */
	DCPContentType const * _dcp_content_type;
	/** The container to put this Film in (flat, scope, etc.) */
	Ratio _container;
	/** DCP resolution (2K or 4K) */
	Resolution _resolution;
	/** Encrypt picture assets */
	bool _encrypt_picture;
	/** Encrypt sound assets */
	bool _encrypt_sound;
	/** Encrypt text (subtitle/closed-caption) assets */
	bool _encrypt_text;
	dcp::Key _key;
	/** context ID used when encrypting picture assets; we keep it so that we can
	 *  re-start picture MXF encodes.
	 */
	std::string _context_id;
	/** bit rate for encoding video using in bits per second */
	EnumIndexedVector<int64_t, VideoEncoding> _video_bit_rate;
	/** Frames per second to run our DCP at */
	int _video_frame_rate;
	/** The date that we should use in a ISDCF name */
	boost::gregorian::date _isdcf_date;
	/** Number of audio channels requested for the DCP */
	int _audio_channels;
	/** If true, the DCP will be written in 3D mode; otherwise in 2D.
	    This will be regardless of what content is on the playlist.
	*/
	bool _three_d;
	bool _sequence;
	bool _interop;
	VideoEncoding _video_encoding;
	dcp::Profile _smpte_profile;
	AudioProcessor const * _audio_processor;
	ReelType _reel_type;
	/** Desired reel length in bytes, if _reel_type == BY_LENGTH */
	int64_t _reel_length;
	/** Reel boundaries (excluding those at the start and end, sorted in ascending order) if _reel_type == CUSTOM */
	std::vector<dcpomatic::DCPTime> _custom_reel_boundaries;
	ReuseBehaviour _reuse_behaviour;
	/** true if the user has ever explicitly set the video frame rate of this film */
	bool _user_explicit_video_frame_rate;
	bool _user_explicit_container;
	bool _user_explicit_resolution;
	bool _user_explicit_interop;
	std::map<dcp::Marker, dcpomatic::DCPTime> _markers;
	std::vector<dcp::Rating> _ratings;
	std::vector<std::string> _content_versions;
	dcp::LanguageTag _name_language;
	TerritoryType _territory_type = TerritoryType::SPECIFIC;
	boost::optional<dcp::LanguageTag::RegionSubtag> _release_territory;
	boost::optional<dcp::LanguageTag> _sign_language_video_language;
	int _version_number;
	dcp::Status _status;
	boost::optional<std::string> _chain;
	boost::optional<std::string> _distributor;
	boost::optional<std::string> _full_content_title_text;
	boost::optional<std::string> _facility;
	boost::optional<std::string> _studio;
	bool _temp_version = false;
	bool _pre_release = false;
	bool _red_band = false;
	bool _two_d_version_of_three_d = false;
	boost::optional<dcp::Luminance> _luminance;
	boost::optional<dcp::LanguageTag> _audio_language;
	int _audio_frame_rate = 48000;

	int _state_version;

	/** true if our state has changed since we last saved it */
	mutable bool _dirty;
	/** film being used as a template, or 0 */
	std::shared_ptr<Film> _template_film;

	std::map<std::string, std::string> _ui_state;

	boost::signals2::scoped_connection _playlist_change_connection;
	boost::signals2::scoped_connection _playlist_order_changed_connection;
	boost::signals2::scoped_connection _playlist_content_change_connection;
	boost::signals2::scoped_connection _playlist_length_change_connection;
	std::list<boost::signals2::connection> _job_connections;
	std::list<boost::signals2::connection> _audio_analysis_connections;

#ifdef DCPOMATIC_SLANG
	/** dB the Slang auto-gain pre-pass currently has baked into every audio
	 *  content (0 = none). Persisted so idempotency survives save/reload. */
	double _slang_auto_gain_db = 0;
	/** per-DCP-channel natural peak/RMS from the last analysis (linear) */
	std::vector<float> _slang_audio_channel_peak;
	std::vector<float> _slang_audio_channel_rms;
	/** audio-mix digest _slang_auto_gain_db was computed for; a re-run whose
	 *  digest matches skips the (expensive) audio replay. */
	std::string _slang_audio_digest;
	/** Drop the recorded auto-gain once the film has no audio content left to
	 *  have it baked into; see the definition for why removal invalidates it
	 *  while an ordinary edit does not. */
	void slang_forget_auto_gain_if_no_audio();
	/** Guards the four members above.  They are written from
	 *  SlangAudioAnalyseJob::run() on the job's own thread and read on the UI
	 *  thread (metadata(), the getters, SlangAudioPipelineView) -- the set_gain()
	 *  calls the job makes just before these post a ContentChange that has the UI
	 *  thread walking _slang_audio_channel_peak in metadata() while run() is
	 *  still assigning it. */
	mutable boost::mutex _slang_audio_mutex;
	/** the in-flight content-add-time gain job, so a second content add can
	 *  cancel-and-restart it instead of racing two additive mutations. */
	std::weak_ptr<SlangAudioAnalyseJob> _slang_audio_gain_job;
	/** the examine jobs this film started, weakly, for started_examine_job() */
	std::vector<std::weak_ptr<Job>> _examine_jobs;
	/** True once this film has been offered the smart-centre upmixer, whatever
	 *  it did with the offer.
	 *
	 *  Needed because "the user chose no processor" and "nobody has ever
	 *  chosen" are the SAME state otherwise: the DCP audio panel's "None" entry
	 *  stores exactly nullptr, which is also what a fresh film has. Without this
	 *  flag, every later content import re-offers the upmixer to a film the user
	 *  deliberately left plain -- and Film::set_audio_processor() resets EVERY
	 *  content's AudioMapping to the processor default, so hand-built routing on
	 *  content that was already in the film is destroyed, with no prompt and no
	 *  undo. */
	bool _slang_smart_center_offered = false;
	/** True once migrate_smart_center_mono_mapping() has run on this film.
	 *
	 *  The migration matches on the mapping PATTERN alone (mono in, both stereo
	 *  legs at unity, nothing on the mono leg), and that pattern is also one a
	 *  user can set deliberately by hand -- three clicks in the audio mapping
	 *  grid, which sets exactly linear 1 -- to run a mono source through the
	 *  stereo matrix as an L/R phantom.  Without a marker the migration is
	 *  not idempotent against the user: it silently reverted that edit on
	 *  every GPU export, every simplified-panel load and every content
	 *  import, and wrote the revert into metadata.xml.
	 *
	 *  Defaults to false for a metadata.xml that predates it, so genuinely old
	 *  projects still get migrated exactly once. */
	bool _slang_mono_mapping_migrated = false;
#endif

};


typedef ChangeSignaller<Film, FilmProperty> FilmChangeSignaller;


#endif
