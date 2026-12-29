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


/** @file  src/film.cc
 *  @brief A representation of some audio, video and subtitle content, and details of
 *  how they should be presented in a DCP.
 */


#include "atmos_content.h"
#include "audio_content.h"
#include "audio_processor.h"
#include "audio_util.h"
#include "change_signaller.h"
#include "cinema.h"
#include "config.h"
#include "constants.h"
#include "cross.h"
#include "dcp_content.h"
#include "dcp_content_type.h"
#include "dcp_film_encoder.h"
#include "dcpomatic_log.h"
#include "digester.h"
#include "environment_info.h"
#include "examine_content_job.h"
#include "exceptions.h"
#include "ffmpeg_audio_stream.h"
#include "ffmpeg_content.h"
#include "ffmpeg_subtitle_stream.h"
#include "file_log.h"
#include "film.h"
#include "film_util.h"
#include "font.h"
#include "job.h"
#include "job_manager.h"
#include "kdm_with_metadata.h"
#include "null_log.h"
#include "playlist.h"
#include "ratio.h"
#include "screen.h"
#ifdef DCPOMATIC_SLANG
#include "slang_audio_analyse_job.h"
#include "slang_bitrate_probe_job.h"
#include "slang_config.h"
#include "slang_source_bitrate.h"
#include "smart_center_upmixer.h"
#endif
#include "text_content.h"
#include "transcode_job.h"
#include "upload_job.h"
#include "variant.h"
#include "video_content.h"
#include "version.h"
#include <libcxml/cxml.h>
#include <dcp/certificate_chain.h>
#include <dcp/cpl.h>
#include <dcp/decrypted_kdm.h>
#include <dcp/filesystem.h>
#include <dcp/local_time.h>
#include <dcp/raw_convert.h>
#include <dcp/reel_asset.h>
#include <dcp/reel_file_asset.h>
#include <dcp/util.h>
#include <libxml++/libxml++.h>
#include <fmt/format.h>
#include <boost/algorithm/string.hpp>
#include <boost/filesystem.hpp>
#include <boost/regex.hpp>
#include <unistd.h>
#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <set>
#include <stdexcept>

#include "i18n.h"


using std::back_inserter;
using std::copy;
using std::cout;
using std::dynamic_pointer_cast;
using std::find;
using std::list;
using std::make_shared;
using std::map;
using std::max;
using std::pair;
using std::runtime_error;
using std::shared_ptr;
using std::string;
using std::vector;
using std::weak_ptr;
using boost::optional;
using boost::is_any_of;
#if BOOST_VERSION >= 106100
using namespace boost::placeholders;
#endif
using dcp::raw_convert;
using namespace dcpomatic;


static constexpr char metadata_file[] = "metadata.xml";
static constexpr char ui_state_file[] = "ui.xml";
static constexpr char assets_file[] = "assets.xml";
static constexpr char info_dir[] = "info";


/* 5 -> 6
 * AudioMapping XML changed.
 * 6 -> 7
 * Subtitle offset changed to subtitle y offset, and subtitle x offset added.
 * 7 -> 8
 * Use <Scale> tag in <VideoContent> rather than <Ratio>.
 * 8 -> 9
 * DCI -> ISDCF
 * 9 -> 10
 * Subtitle X and Y scale.
 *
 * Bumped to 32 for 2.0 branch; some times are expressed in Times rather
 * than frames now.
 *
 * 32 -> 33
 * Changed <Period> to <Subtitle> in FFmpegSubtitleStream
 * 33 -> 34
 * Content only contains audio/subtitle-related tags if those things
 * are present.
 * 34 -> 35
 * VideoFrameType in VideoContent is a string rather than an integer.
 * 35 -> 36
 * EffectColour rather than OutlineColour in Subtitle.
 * 36 -> 37
 * TextContent can be in a Caption tag, and some of the tag names
 * have had Subtitle prefixes or suffixes removed.
 * 37 -> 38
 * VideoContent scale expressed just as "guess" or "custom"
 * 38 -> 39
 * Fade{In,Out} -> VideoFade{In,Out}
 * 39 -> 40
 * ReencodeJ2K -> ReuseBehaviour
 *
 * Bumped to 64 for 2.20.x branch
 * ReelType is now a string, not a number.
 */
int const Film::current_state_version = 64;


/** Construct a Film object in a given directory.
 *
 *  Some initial values are taken from the Config object, and usually then overwritten
 *  by reading in the default template.  Setting up things like _dcp_content_type in
 *  this constructor is useful so that if people configured such things in old versions
 *  they are used when the first default template is written by Config
 *
 *  At some point these config entries can be removed, and this constructor could
 *  perhaps read the default template itself.
 *
 *  @param dir Film directory.
 */

Film::Film(optional<boost::filesystem::path> dir)
	: _playlist(new Playlist)
	, _use_isdcf_name(Config::instance()->use_isdcf_name_by_default())
	, _dcp_content_type(DCPContentType::from_isdcf_name("FTR"))
	, _container(Ratio::from_id("185"))
	, _resolution(Resolution::TWO_K)
	, _encrypt_picture(false)
	, _encrypt_sound(false)
	, _encrypt_text(false)
	, _context_id(dcp::make_uuid())
	, _video_frame_rate(24)
	, _audio_channels(6)
	, _three_d(false)
	, _sequence(true)
	, _interop(Config::instance()->default_interop())
	, _video_encoding(VideoEncoding::JPEG2000)
	, _smpte_profile(dcp::Profile::SMPTE_BV21)
	, _audio_processor(0)
	, _reel_type(ReelType::SINGLE)
	, _reel_length(2000000000)
	, _reuse_behaviour(ReuseBehaviour::RE_WRAP)
	, _user_explicit_video_frame_rate(false)
	, _user_explicit_container(false)
	, _user_explicit_resolution(false)
	, _user_explicit_interop(false)
	, _name_language(dcp::LanguageTag("en-US"))
	, _release_territory(Config::instance()->default_territory())
	, _version_number(1)
	, _status(dcp::Status::FINAL)
	, _audio_language(Config::instance()->default_audio_language())
	, _state_version(current_state_version)
	, _dirty(false)
{
	set_isdcf_date_today();

	auto metadata = Config::instance()->default_metadata();
	if (metadata.find("chain") != metadata.end()) {
		_chain = metadata["chain"];
	}
	if (metadata.find("distributor") != metadata.end()) {
		_distributor = metadata["distributor"];
	}
	/* Studio and Facility have no derivable ground truth (unlike e.g. Territory,
	 * which isdcf_name() computes live from the film's own subtitle state) -- a
	 * brand-new film always gets a value for them, from Config if the user has
	 * set one, or the ISDCF-documented "no registered code" sentinel otherwise
	 * (registry-page.isdcf.com: Studio -> "NULL", Facility -> "NUL"), so the
	 * ISDCF name is never missing these two parts.  A film loaded from an
	 * existing metadata.xml has this default overwritten by read_metadata()
	 * (even to boost::none, if the tag is absent there) -- see the comment
	 * there -- so this default only ever shows through for a film that was
	 * never loaded from disk. */
	_facility = Config::instance()->default_facility().value_or(string("NUL"));
	_studio = Config::instance()->default_studio().value_or(string("NULL"));

	_video_bit_rate[VideoEncoding::JPEG2000] = std::min(static_cast<int64_t>(150000000), Config::instance()->maximum_video_bit_rate(VideoEncoding::JPEG2000));
	_video_bit_rate[VideoEncoding::MPEG2] = std::min(static_cast<int64_t>(5000000), Config::instance()->maximum_video_bit_rate(VideoEncoding::MPEG2));

	_playlist_change_connection = _playlist->Change.connect(bind(&Film::playlist_change, this, _1));
	_playlist_order_changed_connection = _playlist->OrderChange.connect(bind(&Film::playlist_order_changed, this));
	_playlist_content_change_connection = _playlist->ContentChange.connect(bind(&Film::playlist_content_change, this, _1, _2, _3));
	_playlist_length_change_connection = _playlist->LengthChange.connect(bind(&Film::playlist_length_change, this));

	if (dir) {
		_directory = dcp::filesystem::weakly_canonical(*dir);
	}

	if (_directory) {
		_log = make_shared<FileLog>(file("log"));
	} else {
		_log = make_shared<NullLog>();
	}

	_playlist->set_sequence(_sequence);
}

Film::~Film()
{
	for (auto& i: _job_connections) {
		i.disconnect();
	}

	for (auto& i: _audio_analysis_connections) {
		i.disconnect();
	}
}

string
Film::video_identifier() const
{
	string s = container().id()
		+ "_" + resolution_to_string(_resolution)
		+ "_" + _playlist->video_identifier()
		+ "_" + fmt::to_string(_video_frame_rate)
		+ "_" + fmt::to_string(video_bit_rate(video_encoding()));

	if (encrypted()) {
		/* This is insecure but hey, the key is in plaintext in metadata.xml */
		s += "_E" + _key.hex();
	} else {
		s += "_P";
	}

	if (_interop) {
		s += "_I";
		if (_video_encoding == VideoEncoding::MPEG2) {
			s += "_M";
		}
	} else {
		s += "_S";
		switch (_smpte_profile) {
		case dcp::Profile::SMPTE_A:
			s += "_LA";
			break;
		case dcp::Profile::SMPTE_BV20:
			s += "_L20";
			break;
		case dcp::Profile::SMPTE_BV21:
			s += "_L21";
			break;
		}
	}

	if (_three_d) {
		s += "_3D";
	}

	switch (_reuse_behaviour) {
	case ReuseBehaviour::RE_ENCODE:
		s += "_R";
		break;
	case ReuseBehaviour::RE_WRAP:
	case ReuseBehaviour::COPY:
		break;
	}

#ifdef DCPOMATIC_SLANG
	/* The Slang GPU J2K encoder produces a different codestream from OpenJPEG
	   (its rate control and its R-D weighting are its own), so WHICH encoder
	   made the frames MUST be part of the video identity.  Without this, a
	   cancelled export resumed after toggling Slang on/off reuses cached frames
	   from the OTHER encoder and splices two producers into one MXF
	   (verify_encode_contract only checks frames it actually encodes, so it is
	   blind to the fake-written resumed ones). */
	/* slang_path_enabled(), NOT Config::slang().enable directly: the encoder is
	   also switched on by the DCPOMATIC_SLANG env var, so testing the config
	   flag alone here would describe essence the encoder is not producing --
	   which is the very splice this block exists to prevent.  See
	   slang_config.h. */
	/* This used to append the block coder too ("_slang_mq" / "_slang_ht"); the
	   HT coder is gone (2026-07-31) and the suffix is now a bare "_slang".  The
	   change is safe in the direction that matters: a part-made DCP from before
	   it no longer matches, so its frames are re-encoded rather than adopted. */
	if (slang_path_enabled() && _video_encoding == VideoEncoding::JPEG2000) {
		s += "_slang";
	}
#endif

	return s;
}

/** @return The file to write video frame info to */
boost::filesystem::path
Film::info_file(DCPTimePeriod period) const
{
	boost::filesystem::path p;
	p /= info_dir;
	p /= video_identifier() + "_" + fmt::to_string(period.from.get()) + "_" + fmt::to_string(period.to.get());
	return file(p);
}


boost::filesystem::path
Film::audio_analysis_path(shared_ptr<const Playlist> playlist) const
{
	boost::filesystem::path p;

	if (_directory) {
		p = dir("analysis");
	} else {
		p = boost::filesystem::temp_directory_path();
	}

	Digester digester;
	for (auto content: playlist->content()) {
		if (!content->audio) {
			continue;
		}

		digester.add(content->digest());
		digester.add(content->audio->mapping().digest());
		if (playlist->content().size() != 1) {
			/* Analyses should be considered equal regardless of gain
			   if they were made from just one piece of content.  This
			   is because we can fake any gain change in a single-content
			   analysis at the plotting stage rather than having to
			   recompute it.
			*/
			digester.add(content->audio->gain());

			/* Likewise we only care about position if we're looking at a
			 * whole-project view.
			 */
			digester.add(content->position().get());
			digester.add(content->trim_start().get());
			digester.add(content->trim_end().get());
		}
	}

	if (audio_processor()) {
		digester.add(audio_processor()->id());
	}

	digester.add(audio_channels());

	p /= digester.get();
	return p;
}


boost::filesystem::path
Film::assets_path() const
{
	return dir("assets");
}


boost::filesystem::path
Film::subtitle_analysis_path(shared_ptr<const Content> content) const
{
	auto p = dir("analysis");

	Digester digester;
	digester.add(content->digest());
	digester.add(_interop ? "1" : "0");

	if (!content->text.empty()) {
		auto tc = content->text.front();
		digester.add(tc->x_scale());
		digester.add(tc->y_scale());
		for (auto i: tc->fonts()) {
			digester.add(i->id());
		}
		if (tc->effect()) {
			digester.add(tc->effect().get());
		}
		digester.add(tc->line_spacing());
		digester.add(tc->outline_width());
	}

	auto fc = dynamic_pointer_cast<const FFmpegContent>(content);
	if (fc) {
		digester.add(fc->subtitle_stream()->identifier());
	}

	p /= digester.get();
	return p;
}


/** Start a job to send our DCP to the configured TMS */
void
Film::send_dcp_to_tms()
{
	JobManager::instance()->add(make_shared<UploadJob>(dir(dcp_name())));
}

shared_ptr<xmlpp::Document>
Film::metadata(bool with_content_paths) const
{
	auto doc = make_shared<xmlpp::Document>();
	auto root = doc->create_root_node("Metadata");

	cxml::add_text_child(root, "Version", fmt::to_string(current_state_version));
	auto last_write = cxml::add_child(root, "LastWrittenBy");
	last_write->add_child_text(dcpomatic_version);
	last_write->set_attribute("git", dcpomatic_git_commit);
	cxml::add_text_child(root, "Name", _name);
	cxml::add_text_child(root, "UseISDCFName", _use_isdcf_name ? "1" : "0");

	if (_dcp_content_type) {
		cxml::add_text_child(root, "DCPContentType", _dcp_content_type->isdcf_name());
	}

	cxml::add_text_child(root, "Container", _container.id());
	cxml::add_text_child(root, "Resolution", resolution_to_string(_resolution));
	cxml::add_text_child(root, "J2KVideoBitRate", fmt::to_string(_video_bit_rate[VideoEncoding::JPEG2000]));
	cxml::add_text_child(root, "MPEG2VideoBitRate", fmt::to_string(_video_bit_rate[VideoEncoding::MPEG2]));
	cxml::add_text_child(root, "VideoFrameRate", fmt::to_string(_video_frame_rate));
	cxml::add_text_child(root, "AudioFrameRate", fmt::to_string(_audio_frame_rate));
	cxml::add_text_child(root, "ISDCFDate", boost::gregorian::to_iso_string(_isdcf_date));
	cxml::add_text_child(root, "AudioChannels", fmt::to_string(_audio_channels));
#ifdef DCPOMATIC_SLANG
	/* Copy under the lock, then emit from the copies: these four are written on
	 * the analysis job's thread, and the ContentChange it posts just before them
	 * can have us here walking the peak vector while run() is still assigning
	 * it.  Don't hold the lock across the xmlpp calls. */
	double slang_gain;
	string slang_digest;
	vector<float> slang_peak;
	vector<float> slang_rms;
	{
		boost::mutex::scoped_lock lm(_slang_audio_mutex);
		slang_gain = _slang_auto_gain_db;
		slang_digest = _slang_audio_digest;
		slang_peak = _slang_audio_channel_peak;
		slang_rms = _slang_audio_channel_rms;
	}
	/* Persisted so the Slang auto-gain stays idempotent across save/reload:
	 * without the baked-in contribution, a reopened film would treat slang's
	 * own gain as user gain and mis-normalise on the next analysis. */
	cxml::add_text_child(root, "SlangAutoGainDB", fmt::to_string(slang_gain));
	if (!slang_digest.empty()) {
		cxml::add_text_child(root, "SlangAudioDigest", slang_digest);
	}
	/* Per-DCP-channel result of the last GPU audio analysis, so the simplified
	 * UI's audio-pipeline display survives a save/reload without re-running the
	 * (expensive) replay -- which the mix digest above deliberately skips when
	 * nothing has changed. */
	if (!slang_peak.empty()) {
		auto stats = cxml::add_child(root, "SlangAudioStats");
		for (size_t i = 0; i < slang_peak.size(); ++i) {
			auto channel = cxml::add_child(stats, "Channel");
			cxml::add_text_child(channel, "Peak", fmt::to_string(slang_peak[i]));
			cxml::add_text_child(
				channel, "RMS",
				fmt::to_string(i < slang_rms.size() ? slang_rms[i] : 0.0f)
				);
		}
	}
	/* "This film has already been offered the smart-centre upmixer" -- see the
	 * member's declaration.  Written unconditionally so an existing project
	 * picks up the flag the first time it is saved by this version; absent in
	 * an older metadata.xml, which read_metadata() handles below. */
	cxml::add_text_child(root, "SlangSmartCentreOffered", _slang_smart_center_offered ? "1" : "0");
	cxml::add_text_child(root, "SlangMonoMappingMigrated", _slang_mono_mapping_migrated ? "1" : "0");
#endif
	cxml::add_text_child(root, "ThreeD", _three_d ? "1" : "0");
	cxml::add_text_child(root, "Sequence", _sequence ? "1" : "0");
	cxml::add_text_child(root, "Interop", _interop ? "1" : "0");
	cxml::add_text_child(root, "VideoEncoding", video_encoding_to_string(_video_encoding));
	cxml::add_text_child(root, "SMPTEProfile", dcp::profile_to_string(_smpte_profile));
	/* We don't need this any more, but writing it makes the metadata backwards compatible */
	cxml::add_text_child(root, "Encrypted", encrypted() ? "1" : "0");
	cxml::add_text_child(root, "EncryptPicture", _encrypt_picture ? "1" : "0");
	cxml::add_text_child(root, "EncryptSound", _encrypt_sound ? "1" : "0");
	cxml::add_text_child(root, "EncryptText", _encrypt_text ? "1" : "0");
	cxml::add_text_child(root, "Key", _key.hex());
	cxml::add_text_child(root, "ContextID", _context_id);
	if (_audio_processor) {
		cxml::add_text_child(root, "AudioProcessor", _audio_processor->id());
	}
	cxml::add_text_child(root, "ReelType", reel_type_to_string(_reel_type));
	cxml::add_text_child(root, "ReelLength", fmt::to_string(_reel_length));
	for (auto boundary: _custom_reel_boundaries) {
		cxml::add_text_child(root, "CustomReelBoundary", fmt::to_string(boundary.get()));
	}
	cxml::add_text_child(root, "ReuseBehaviour", dcpomatic::film::reuse_behaviour_to_string(_reuse_behaviour));
	cxml::add_text_child(root, "UserExplicitVideoFrameRate", _user_explicit_video_frame_rate ? "1" : "0");
	for (auto const& marker: _markers) {
		auto m = cxml::add_child(root, "Marker");
		m->set_attribute("type", dcp::marker_to_string(marker.first));
		m->add_child_text(fmt::to_string(marker.second.get()));
	}
	for (auto i: _ratings) {
		i.as_xml(cxml::add_child(root, "Rating"));
	}
	for (auto i: _content_versions) {
		cxml::add_text_child(root, "ContentVersion", i);
	}
	cxml::add_text_child(root, "NameLanguage", _name_language.as_string());
	cxml::add_text_child(root, "TerritoryType", territory_type_to_string(_territory_type));
	if (_release_territory) {
		cxml::add_text_child(root, "ReleaseTerritory", _release_territory->subtag());
	}
	if (_sign_language_video_language) {
		cxml::add_text_child(root, "SignLanguageVideoLanguage", _sign_language_video_language->as_string());
	}
	cxml::add_text_child(root, "VersionNumber", fmt::to_string(_version_number));
	cxml::add_text_child(root, "Status", dcp::status_to_string(_status));
	if (_chain) {
		cxml::add_text_child(root, "Chain", *_chain);
	}
	if (_distributor) {
		cxml::add_text_child(root, "Distributor", *_distributor);
	}
	if (_facility) {
		cxml::add_text_child(root, "Facility", *_facility);
	}
	if (_studio) {
		cxml::add_text_child(root, "Studio", *_studio);
	}
	if (_full_content_title_text) {
		cxml::add_text_child(root, "FullContentTitleText", *_full_content_title_text);
	}
	cxml::add_text_child(root, "TempVersion", _temp_version ? "1" : "0");
	cxml::add_text_child(root, "PreRelease", _pre_release ? "1" : "0");
	cxml::add_text_child(root, "RedBand", _red_band ? "1" : "0");
	cxml::add_text_child(root, "TwoDVersionOfThreeD", _two_d_version_of_three_d ? "1" : "0");
	if (_luminance) {
		cxml::add_text_child(root, "LuminanceValue", fmt::to_string(_luminance->value()));
		cxml::add_text_child(root, "LuminanceUnit", dcp::Luminance::unit_to_string(_luminance->unit()));
	}
	cxml::add_text_child(root, "UserExplicitContainer", _user_explicit_container ? "1" : "0");
	cxml::add_text_child(root, "UserExplicitResolution", _user_explicit_resolution ? "1" : "0");
	cxml::add_text_child(root, "UserExplicitInterop", _user_explicit_interop ? "1" : "0");
	if (_audio_language) {
		cxml::add_text_child(root, "AudioLanguage", _audio_language->as_string());
	}
	_playlist->as_xml(
		cxml::add_child(root, "Playlist"),
		with_content_paths,
		Config::instance()->relative_paths() ? PathBehaviour::MAKE_RELATIVE : PathBehaviour::KEEP_ABSOLUTE,
		directory()
		);

	return doc;
}

void
Film::write_metadata(boost::filesystem::path path) const
{
	metadata()->write_to_file_formatted(path.string());
}

/** Write state to our `metadata' file */
void
Film::write_metadata()
{
	DCPOMATIC_ASSERT(directory());
	dcp::filesystem::create_directories(directory().get());
	auto const filename = file(metadata_file);
	try {
		metadata()->write_to_file_formatted(filename.string());
	} catch (xmlpp::exception& e) {
		throw FileError(fmt::format("Could not write metadata file ({})", e.what()), filename.string());
	}
	set_dirty(false);
}

/** Write a template from this film */
void
Film::write_template(boost::filesystem::path path) const
{
	dcp::filesystem::create_directories(path.parent_path());
	shared_ptr<xmlpp::Document> doc = metadata(false);
	metadata(false)->write_to_file_formatted(path.string());
}

/** Read state from our metadata file.
 *  @return Notes about things that the user should know about, or empty.
 */
list<string>
Film::read_metadata(optional<boost::filesystem::path> path)
{
	if (!path) {
		if (dcp::filesystem::exists(file("metadata")) && !dcp::filesystem::exists(file(metadata_file))) {
			throw runtime_error(
				variant::insert_dcpomatic(
					_("This film was created with an older version of {}, and unfortunately it cannot "
					  "be loaded into this version.  You will need to create a new Film, re-add your "
					  "content and set it up again.  Sorry!")
					)
				);
		}

		path = file(metadata_file);
	}

	if (!dcp::filesystem::exists(*path)) {
		throw FileNotFoundError(*path);
	}

	cxml::Document f("Metadata");
	f.read_file(dcp::filesystem::fix_long_path(path.get()));

	_state_version = f.number_child<int>("Version");
	if (_state_version > current_state_version) {
		throw runtime_error(variant::insert_dcpomatic(_("This film was created with a newer version of {}, and it cannot be loaded into this version.  Sorry!")));
	} else if (_state_version < current_state_version) {
		/* This is an older version; save a copy (if we haven't already) */
		auto const older = path->parent_path() / fmt::format("metadata.{}.xml", _state_version);
		if (!dcp::filesystem::is_regular_file(older)) {
			try {
				dcp::filesystem::copy_file(*path, older);
			} catch (...) {
				/* Never mind; at least we tried */
			}
		}
	}

	if (auto last = f.optional_node_child("LastWrittenBy")) {
		_last_written_by = LastWrittenBy{last->content(), last->string_attribute("git")};
	}

	_name = f.string_child("Name");
	if (_state_version >= 9) {
		_use_isdcf_name = f.bool_child("UseISDCFName");
		_isdcf_date = boost::gregorian::from_undelimited_string(f.string_child("ISDCFDate"));
	} else {
		_use_isdcf_name = f.bool_child("UseDCIName");
		_isdcf_date = boost::gregorian::from_undelimited_string(f.string_child("DCIDate"));
	}


	{
		auto c = f.optional_string_child("DCPContentType");
		if (c) {
			_dcp_content_type = DCPContentType::from_isdcf_name(c.get());
		}
	}

	{
		if (auto c = f.optional_string_child("Container")) {
			_container = Ratio::from_id(c.get());
		}
	}

	_resolution = string_to_resolution(f.string_child("Resolution"));
	if (auto j2k = f.optional_number_child<int>("J2KBandwidth")) {
		_video_bit_rate[VideoEncoding::JPEG2000] = *j2k;
	} else {
		_video_bit_rate[VideoEncoding::JPEG2000] = f.number_child<int64_t>("J2KVideoBitRate");
	}
	_video_bit_rate[VideoEncoding::MPEG2] = f.optional_number_child<int64_t>("MPEG2VideoBitRate").get_value_or(5000000);
	_video_frame_rate = f.number_child<int>("VideoFrameRate");
	_audio_frame_rate = f.optional_number_child<int>("AudioFrameRate").get_value_or(48000);
	auto encrypted = f.optional_bool_child("Encrypted").get_value_or(false);
	_encrypt_picture = f.optional_bool_child("EncryptPicture").get_value_or(encrypted);
	_encrypt_sound = f.optional_bool_child("EncryptSound").get_value_or(encrypted);
	_encrypt_text = f.optional_bool_child("EncryptText").get_value_or(encrypted);
	_audio_channels = f.number_child<int>("AudioChannels");
	/* We used to allow odd numbers (and zero) channels, but it's just not worth
	   the pain.
	*/
	if (_audio_channels == 0) {
		_audio_channels = 2;
	} else if ((_audio_channels % 2) == 1) {
		_audio_channels++;
	}
#ifdef DCPOMATIC_SLANG
	{
		/* For symmetry with the setters; nothing else should be looking at this
		 * film yet, but the members are guarded, so guard them here too. */
		boost::mutex::scoped_lock lm(_slang_audio_mutex);
		_slang_auto_gain_db = f.optional_number_child<double>("SlangAutoGainDB").get_value_or(0);
		_slang_audio_digest = f.optional_string_child("SlangAudioDigest").get_value_or("");
		_slang_audio_channel_peak.clear();
		_slang_audio_channel_rms.clear();
		if (auto stats = f.optional_node_child("SlangAudioStats")) {
			for (auto channel: stats->node_children("Channel")) {
				_slang_audio_channel_peak.push_back(channel->number_child<float>("Peak"));
				_slang_audio_channel_rms.push_back(channel->number_child<float>("RMS"));
			}
		}
	}
#endif

	if (f.optional_bool_child("SequenceVideo")) {
		_sequence = f.bool_child("SequenceVideo");
	} else {
		_sequence = f.bool_child("Sequence");
	}

	_three_d = f.bool_child("ThreeD");
	_interop = f.bool_child("Interop");
	if (auto encoding = f.optional_string_child("VideoEncoding")) {
		_video_encoding = string_to_video_encoding(*encoding);
	}
	if (f.optional_bool_child("LimitToSMPTEBv20").get_value_or(false)) {
		_smpte_profile = dcp::Profile::SMPTE_BV20;
	}
	if (auto profile = f.optional_string_child("SMPTEProfile")) {
		_smpte_profile = dcp::string_to_profile(*profile);
	}
	_key = dcp::Key(f.string_child("Key"));
	_context_id = f.optional_string_child("ContextID").get_value_or(dcp::make_uuid());

	if (f.optional_string_child("AudioProcessor")) {
		_audio_processor = AudioProcessor::from_id(f.string_child("AudioProcessor"));
	} else {
		_audio_processor = 0;
	}

	/* The read path sets _audio_channels directly (above), bypassing
	 * set_audio_channels' clamp; a film saved by an older build -- or
	 * narrowed by hand -- can open below the floor of the processor this
	 * same file restores, which would silently lose anything mapped past
	 * the end of the buffer (the upmixer's mono leg). */
	if (_audio_channels < minimum_audio_channels()) {
		LOG_GENERAL(N_("Film: audio channels raised from {} to {} on load; the "
			       "stored count was below the audio processor's output."),
			    _audio_channels, minimum_audio_channels());
		_audio_channels = minimum_audio_channels();
	}

	if (_audio_processor && !Config::instance()->show_experimental_audio_processors()) {
		auto ap = AudioProcessor::visible();
		if (find(ap.begin(), ap.end(), _audio_processor) == ap.end()) {
			Config::instance()->set_show_experimental_audio_processors(true);
		}
	}

#ifdef DCPOMATIC_SLANG
	/* Absent in a metadata.xml written before this flag existed.  Default it
	 * from the state the film is in rather than to false: a film that already
	 * HAS a processor has plainly been through the offer, and defaulting such a
	 * film to "not offered" would re-run the mono-mapping migration on it -- the
	 * one-shot behaviour the flag exists to give.  A film with no processor
	 * stays offerable, which is the pre-existing behaviour for those.
	 * Read here rather than with the other Slang members above, because it
	 * depends on _audio_processor, which is only read a few lines up. */
	_slang_smart_center_offered =
		f.optional_bool_child("SlangSmartCentreOffered").get_value_or(static_cast<bool>(_audio_processor));
	/* Defaults to FALSE when absent, unlike the flag above: a project written
	 * before this existed is exactly the project the migration is for, and must
	 * still get its one run. */
	_slang_mono_mapping_migrated =
		f.optional_bool_child("SlangMonoMappingMigrated").get_value_or(false);
#endif

	if (_state_version >= 64) {
		_reel_type = string_to_reel_type(f.string_child("ReelType"));
	} else {
		_reel_type = static_cast<ReelType>(f.optional_number_child<int>("ReelType").get_value_or(static_cast<int>(ReelType::SINGLE)));
	}

	_reel_length = f.optional_number_child<int64_t>("ReelLength").get_value_or(2000000000);
	for (auto boundary: f.node_children("CustomReelBoundary")) {
		_custom_reel_boundaries.push_back(DCPTime(raw_convert<int64_t>(boundary->content())));
	}
	if (auto behaviour = f.optional_string_child("ReuseBehaviour")) {
		_reuse_behaviour = dcpomatic::film::reuse_behaviour_from_string(*behaviour);
	}
	if (f.optional_bool_child("ReencodeJ2K").get_value_or(false)) {
		_reuse_behaviour = ReuseBehaviour::RE_ENCODE;
	}
	_user_explicit_video_frame_rate = f.optional_bool_child("UserExplicitVideoFrameRate").get_value_or(false);

	for (auto i: f.node_children("Marker")) {
		auto type = i->optional_string_attribute("Type");
		if (!type) {
			type = i->string_attribute("type");
		}
		_markers[dcp::marker_from_string(*type)] = DCPTime(dcp::raw_convert<DCPTime::Type>(i->content()));
	}

	for (auto i: f.node_children("Rating")) {
		_ratings.push_back(dcp::Rating(i));
	}

	for (auto i: f.node_children("ContentVersion")) {
		_content_versions.push_back(i->content());
	}

	auto name_language = f.optional_string_child("NameLanguage");
	if (name_language) {
		_name_language = dcp::LanguageTag(*name_language);
	}
	auto territory_type = f.optional_string_child("TerritoryType");
	if (territory_type) {
		_territory_type = string_to_territory_type(*territory_type);
	}
	auto release_territory = f.optional_string_child("ReleaseTerritory");
	if (release_territory) {
		_release_territory = dcp::LanguageTag::RegionSubtag(*release_territory);
	}

	auto sign_language_video_language = f.optional_string_child("SignLanguageVideoLanguage");
	if (sign_language_video_language) {
		_sign_language_video_language = dcp::LanguageTag(*sign_language_video_language);
	}

	_version_number = f.optional_number_child<int>("VersionNumber").get_value_or(1);

	auto status = f.optional_string_child("Status");
	if (status) {
		_status = dcp::string_to_status(*status);
	}

	_chain = f.optional_string_child("Chain");
	_distributor = f.optional_string_child("Distributor");
	/* Unconditional, and to boost::none (via optional_string_child) when the tag
	 * is absent: this must NOT leave the constructor's NULL/NUL default (see
	 * Film::Film()) standing for a film loaded from an existing metadata.xml
	 * that predates it, or an old project would retroactively gain those
	 * sentinels in its ISDCF name the next time it's opened. */
	_facility = f.optional_string_child("Facility");
	_studio = f.optional_string_child("Studio");
	_temp_version = f.optional_bool_child("TempVersion").get_value_or(false);
	_pre_release = f.optional_bool_child("PreRelease").get_value_or(false);
	_red_band = f.optional_bool_child("RedBand").get_value_or(false);
	_two_d_version_of_three_d = f.optional_bool_child("TwoDVersionOfThreeD").get_value_or(false);
	_full_content_title_text = f.optional_string_child("FullContentTitleText");

	auto value = f.optional_number_child<float>("LuminanceValue");
	auto unit = f.optional_string_child("LuminanceUnit");
	if (value && unit) {
		_luminance = dcp::Luminance(*value, dcp::Luminance::string_to_unit(*unit));
	}

	/* Disable guessing for files made in previous DCP-o-matic versions */
	_user_explicit_container = f.optional_bool_child("UserExplicitContainer").get_value_or(true);
	_user_explicit_resolution = f.optional_bool_child("UserExplicitResolution").get_value_or(true);
	_user_explicit_interop = f.optional_bool_child("UserExplicitInterop").get_value_or(true);

	auto audio_language = f.optional_string_child("AudioLanguage");
	if (audio_language) {
		_audio_language = dcp::LanguageTag(*audio_language);
	} else {
		_audio_language = boost::none;
	}

	/* Read the old ISDCFMetadata tag from 2.14.x metadata */
	auto isdcf = f.optional_node_child("ISDCFMetadata");
	if (isdcf) {
		if (auto territory = isdcf->optional_string_child("Territory")) {
			try {
				_release_territory = dcp::LanguageTag::RegionSubtag(*territory);
			} catch (...) {
				/* Invalid region subtag; just ignore it */
			}
		}
		if (auto audio_language = isdcf->optional_string_child("AudioLanguage")) {
			try {
				_audio_language = dcp::LanguageTag(*audio_language);
			} catch (...) {
				/* Invalid language tag; just ignore it */
			}
		}
		if (auto content_version = isdcf->optional_string_child("ContentVersion")) {
			_content_versions.push_back(*content_version);
		}
		if (auto rating = isdcf->optional_string_child("Rating")) {
			_ratings.push_back(dcp::Rating("", *rating));
		}
		if (auto mastered_luminance = isdcf->optional_number_child<float>("MasteredLuminance")) {
			if (*mastered_luminance > 0) {
				_luminance = dcp::Luminance(*mastered_luminance, dcp::Luminance::Unit::FOOT_LAMBERT);
			}
		}
		_studio = isdcf->optional_string_child("Studio");
		_facility = isdcf->optional_string_child("Facility");
		_temp_version = isdcf->optional_bool_child("TempVersion").get_value_or(false);
		_pre_release = isdcf->optional_bool_child("PreRelease").get_value_or(false);
		_red_band = isdcf->optional_bool_child("RedBand").get_value_or(false);
		_two_d_version_of_three_d = isdcf->optional_bool_child("TwoDVersionOfThreeD").get_value_or(false);
		_chain = isdcf->optional_string_child("Chain");
	}

	list<string> notes;
	_playlist->set_from_xml(shared_from_this(), f.node_child("Playlist"), _state_version, notes);

	/* Write backtraces to this film's directory, until another film is loaded */
	if (_directory) {
		set_backtrace_file(file("backtrace.txt"));
	}

	set_dirty(false);

	/* Clear out possibly-invalid stream IDs (that were created by auto-numbering in previous versions
	 * which doesn't happen in this one).  The content will be re-examined after the film is loaded.
	 * Before 2.18.26 we wrote IDs which might now fail.  In 2.18.30 we added this check, to mistrust
	 * any existing IDs and to re-create them.
	 */
	if (!last_written_by_git() && last_written_by_earlier_than(2, 18, 30)) {
		for (auto content: _playlist->content()) {
			if (auto ffmpeg = dynamic_pointer_cast<FFmpegContent>(content)) {
				ffmpeg->remove_stream_ids();
			}
		}
	}

	return notes;
}

/** Given a directory name, return its full path within the Film's directory.
 *  @param d directory name within the Film's directory.
 *  @param create true to create the directory (and its parents) if they do not exist.
 */
boost::filesystem::path
Film::dir(boost::filesystem::path d, bool create) const
{
	DCPOMATIC_ASSERT(_directory);

	boost::filesystem::path p;
	p /= _directory.get();
	p /= d;

	if (create) {
		dcp::filesystem::create_directories(p);
	}

	return p;
}

/** Given a file or directory name, return its full path within the Film's directory.
 *  Any required parent directories will be created.
 */
boost::filesystem::path
Film::file(boost::filesystem::path f) const
{
	DCPOMATIC_ASSERT(_directory);

	boost::filesystem::path p;
	p /= _directory.get();
	p /= f;

	dcp::filesystem::create_directories(p.parent_path());

	return p;
}

list<int>
Film::mapped_audio_channels() const
{
	list<int> mapped;
	auto const highest_channel = audio_channels() - 1;

	auto maybe_add = [&mapped, highest_channel](int channel) {
		if (channel <= highest_channel) {
			mapped.push_back(channel);
		}
	};

	if (audio_processor()) {
		/* Assume all a processor's declared output channels are mapped */
		for (int i = 0; i < audio_processor()->out_channels(); ++i) {
			maybe_add(i);
		}

		/* Check to see if channels that the processor passes through are mapped */
		auto pass = AudioProcessor::pass_through();
		for (auto i: content()) {
			if (i->audio) {
				for (auto c: i->audio->mapping().mapped_output_channels()) {
					if (std::find(pass.begin(), pass.end(), dcp::Channel(c)) != pass.end()) {
						maybe_add(c);
					}
				}
			}
		}

	} else {
		for (auto i: content()) {
			if (i->audio) {
				for (auto c: i->audio->mapping().mapped_output_channels()) {
					maybe_add(c);
				}
			}
		}

		mapped.sort();
		mapped.unique();
	}

	return mapped;
}


pair<optional<dcp::LanguageTag>, vector<dcp::LanguageTag>>
Film::open_text_languages(bool* burnt_in, bool* caption) const
{
	if (burnt_in) {
		*burnt_in = true;
	}

	pair<optional<dcp::LanguageTag>, vector<dcp::LanguageTag>> result;
	for (auto i: content()) {
		auto dcp = dynamic_pointer_cast<DCPContent>(i);
		for (auto const& text: i->text) {
			auto const use = text->use() ||
				(dcp && (dcp->reference_text(TextType::OPEN_SUBTITLE) || dcp->reference_text(TextType::OPEN_CAPTION)));

			if (use && is_open(text->type())) {
				if (!text->burn() && burnt_in) {
					*burnt_in = false;
				}
				if (text->language()) {
					if (text->language_is_additional()) {
						result.second.push_back(text->language().get());
					} else {
						result.first = text->language().get();
						if (caption && text->type() == TextType::OPEN_CAPTION) {
							*caption = true;
						}
					}
				}
			}
		}
		if (i->video && i->video->burnt_subtitle_language()) {
			result.first = i->video->burnt_subtitle_language();
		}
	}

	std::sort(result.second.begin(), result.second.end());
	auto last = std::unique(result.second.begin(), result.second.end());
	result.second.erase(last, result.second.end());
	return result;
}


vector<dcp::LanguageTag>
Film::closed_text_languages(bool* caption) const
{
	vector<dcp::LanguageTag> result;
	for (auto i: content()) {
		for (auto text: i->text) {
			if (text->use() && is_closed(text->type()) && text->dcp_track() && text->dcp_track()->language) {
				result.push_back(*text->dcp_track()->language);
				if (caption && result.size() == 1 && text->type() == TextType::CLOSED_CAPTION) {
					*caption = true;
				}
			}
		}
	}

	return result;
}


/** @return a ISDCF-compliant name for a DCP of this film */
string
Film::isdcf_name(bool if_created_now) const
{
	string isdcf_name;

	auto raw_name = name();

	auto to_upper = [](string s) {
		transform(s.begin(), s.end(), s.begin(), ::toupper);
		return s;
	};

	/* Split the raw name up into words */
	vector<string> words;
	split(words, raw_name, is_any_of(" _"));

	string fixed_name;

	/* Add each word to fixed_name */
	for (auto i: words) {
		string w = careful_string_filter(i, L"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-");

		/* First letter is always capitalised */
		w[0] = toupper(w[0]);

		/* Count caps in w */
		size_t caps = 0;
		for (size_t j = 0; j < w.size(); ++j) {
			if (isupper(w[j])) {
				++caps;
			}
		}

		/* If w is all caps make the rest of it lower case, otherwise
		   leave it alone.
		*/
		if (caps == w.size()) {
			for (size_t j = 1; j < w.size(); ++j) {
				w[j] = tolower(w[j]);
			}
		}

		for (size_t j = 0; j < w.size(); ++j) {
			fixed_name += w[j];
		}
	}

	isdcf_name += fixed_name.substr(0, Config::instance()->isdcf_name_part_length());

	if (dcp_content_type()) {
		isdcf_name += "_" + dcp_content_type()->isdcf_name();
		string version = "1";
		if (_interop) {
			if (!_content_versions.empty()) {
				auto cv = _content_versions[0];
				if (!cv.empty() && std::all_of(cv.begin(), cv.end(), isdigit)) {
					version = cv;
				}
			}
		} else {
			version = fmt::to_string(_version_number);
		}
		isdcf_name += "-" + version;
	}

	if (_temp_version) {
		isdcf_name += "-Temp";
	}

	if (_pre_release) {
		isdcf_name += "-Pre";
	}

	if (_red_band) {
		isdcf_name += "-RedBand";
	}

	if (_chain && !_chain->empty()) {
		isdcf_name += "-" + *_chain;
	}

	if (three_d()) {
		isdcf_name += "-3D";
	}

	if (_two_d_version_of_three_d) {
		isdcf_name += "-2D";
	}

	if (_luminance) {
		isdcf_name += fmt::format("-{}fl", std::round(_luminance->value_in_foot_lamberts() * 10));
	}

	if (video_frame_rate() != 24) {
		isdcf_name += "-" + fmt::to_string(video_frame_rate());
	}

	isdcf_name += "_" + container().isdcf_name();

	auto content_list = content();

	/* XXX: this uses the first bit of content only */

	/* Interior aspect ratio.  The standard says we don't do this for trailers, for some strange reason */
	if (dcp_content_type() && dcp_content_type()->libdcp_kind() != dcp::ContentKind::TRAILER) {
		auto first_video = std::find_if(content_list.begin(), content_list.end(), [](shared_ptr<Content> c) { return static_cast<bool>(c->video); });
		if (first_video != content_list.end()) {
			optional<float> first_ratio;
			/* If it's a DCP, try to use its MainPictureActiveArea */
			if (auto dcp = dynamic_pointer_cast<DCPContent>(*first_video)) {
				if (auto mpaa = dcp->main_picture_active_area()) {
					first_ratio = lrintf(mpaa->ratio() * 100);
				}
			}
			/* If that didn't work, just try to use the video size */
			auto scaled_size = (*first_video)->video->scaled_size(frame_size());
			if (!first_ratio && scaled_size) {
				first_ratio = lrintf(scaled_size->ratio() * 100);
			}
			/* Add it to the name if we found a ratio and it's different to the container */
			if (first_ratio && *first_ratio != lrintf(container().ratio() * 100)) {
				isdcf_name += "-" + fmt::to_string(*first_ratio);
			}
		}
	}

	auto entry_for_language = [](dcp::LanguageTag const& tag) {
		/* Look up what we should be using for this tag in the DCNC name */
		for (auto const& dcnc: dcp::dcnc_tags()) {
			if (tag.as_string() == dcnc.first) {
				return dcnc.second;
			}
		}
		/* Fallback to the language subtag, if there is one */
		return tag.language() ? tag.language()->subtag() : "XX";
	};

	auto audio_language = _audio_language ? entry_for_language(*_audio_language) : "XX";

	isdcf_name += "_" + to_upper(audio_language);

	bool burnt_in;
	bool open_caption = false;
	auto const open_langs = open_text_languages(&burnt_in, &open_caption);

	bool closed_caption = false;
	auto const closed_langs = closed_text_languages(&closed_caption);

	/* Also used below, for the Territory/Rating part's TD/TL fallback: true iff
	 * the film currently carries a subtitle (open or closed) language, i.e. iff
	 * the block above is about to add anything other than the plain "-XX" of
	 * "no subtitles". */
	bool has_text_language = false;

	auto entry_for_open_language = [&entry_for_language, &to_upper](dcp::LanguageTag const& tag, bool burnt_in) {
		auto lang = entry_for_language(tag);
		if (burnt_in) {
			transform(lang.begin(), lang.end(), lang.begin(), ::tolower);
		} else {
			lang = to_upper(lang);
		}
		return lang;
	};

	if (open_langs.first && open_langs.first->language()) {
		isdcf_name += "-" + entry_for_open_language(*open_langs.first, burnt_in);
		if (Config::instance()->add_multiple_open_text_languages_to_isdcf_name()) {
			for (auto const& lang: open_langs.second) {
				if (lang.language()) {
					isdcf_name += "-" + entry_for_open_language(lang, burnt_in);
				}
			}
		}
		if (open_caption) {
			isdcf_name += "-OCAP";
		}
		has_text_language = true;
	} else if (!closed_langs.empty()) {
		isdcf_name += "-" + to_upper(entry_for_language(closed_langs[0]));
		if (closed_caption) {
			isdcf_name += "-CCAP";
		}
		has_text_language = true;
	} else {
		/* No subtitles */
		isdcf_name += "-XX";
	}

	if (_territory_type == TerritoryType::INTERNATIONAL_TEXTED) {
		isdcf_name += "_INT-TD";
	} else if (_territory_type == TerritoryType::INTERNATIONAL_TEXTLESS) {
		isdcf_name += "_INT-TL";
	} else if (_release_territory) {
		auto territory = _release_territory->subtag();
		isdcf_name += "_" + to_upper(territory);
		if (!_ratings.empty()) {
			auto label = _ratings[0].label;
			boost::erase_all(label, "+");
			boost::erase_all(label, "-");
			isdcf_name += "-" + label;
		}
	} else {
		/* Neither an explicit territory type (International Texted/Textless)
		 * nor a specific release territory has been set -- the state every new
		 * Film starts in.  The ISDCF name must not simply omit this part (see
		 * registry-page.isdcf.com): fall back to the TD/TL sentinel that
		 * matches the film's own current subtitle state, computed live from
		 * the SAME check the Language part above just made (rather than a
		 * stored/cached flag) so this can never go stale as text content is
		 * added or removed later.  Any EXPLICIT choice above (a real region,
		 * or an explicit Texted/Textless pick) is untouched by this branch. */
		isdcf_name += has_text_language ? "_INT-TD" : "_INT-TL";
	}

	/* Count mapped audio channels */

	auto mapped = mapped_audio_channels();

	auto ch = audio_channel_types(mapped, audio_channels());
	if (!ch.first && !ch.second) {
		isdcf_name += "_MOS";
	} else if (ch.first) {
		isdcf_name += fmt::format("_{}{}", ch.first, ch.second);
	}

	if (audio_channels() > static_cast<int>(dcp::Channel::HI) && find(mapped.begin(), mapped.end(), static_cast<int>(dcp::Channel::HI)) != mapped.end()) {
		isdcf_name += "-HI";
	}
	if (audio_channels() > static_cast<int>(dcp::Channel::VI) && find(mapped.begin(), mapped.end(), static_cast<int>(dcp::Channel::VI)) != mapped.end()) {
		isdcf_name += "-VI";
	}

	if (find_if(content_list.begin(), content_list.end(), [](shared_ptr<Content> c) { return static_cast<bool>(c->atmos); }) != content_list.end()) {
		isdcf_name += "-IAB";
	}

	isdcf_name += "_" + resolution_to_string(_resolution);

	if (_studio && _studio->length() >= 2) {
		isdcf_name += "_" + to_upper(_studio->substr(0, 4));
	}

	if (if_created_now) {
		isdcf_name += "_" + boost::gregorian::to_iso_string(boost::gregorian::day_clock::local_day());
	} else {
		isdcf_name += "_" + boost::gregorian::to_iso_string(_isdcf_date);
	}

	/* >= 2, not >= 3.  The DCNC Facility field is TWO OR THREE characters
	 * ([A-Z0-9]{2,3} -- the same rule Clairmeta's check_dcnc_compliance
	 * applies), so a registered two-character facility code used to be dropped
	 * from the name entirely.  That is worse than writing it: an omitted field
	 * does not leave a gap, it shortens the name to 11 parts, and a QC tool
	 * splitting on "_" then reads every field after it against the wrong
	 * position.  (Studio, just above, has always used its own correct minimum
	 * of 2 for a {2,4} field.) */
	if (_facility && _facility->length() >= 2) {
		isdcf_name += "_" + to_upper(_facility->substr(0, 3));
	}

	if (_interop) {
		isdcf_name += "_IOP";
	} else {
		isdcf_name += "_SMPTE";
	}

	if (three_d()) {
		isdcf_name += "-3D";
	}

	if (dcpomatic::film::is_vf(shared_from_this())) {
		isdcf_name += "_VF";
	} else {
		isdcf_name += "_OV";
	}

	return isdcf_name;
}

/** @return name to give the DCP */
string
Film::dcp_name(bool if_created_now) const
{
	string unfiltered;
	if (use_isdcf_name()) {
		return careful_string_filter(isdcf_name(if_created_now));
	}

	return careful_string_filter(name());
}

void
Film::set_directory(boost::filesystem::path d)
{
	_directory = d;
	/* Re-point the log at the new directory. _log is a FileLog built once in the
	 * constructor from file("log"), which resolves to an ABSOLUTE path there and
	 * then never changes; the only caller of this setter (the simplified
	 * interface's "Change..." output-folder control) moves the project and
	 * deletes the old directory afterwards, so without this every later log
	 * write would fopen a path that no longer exists. FileLog::do_log then
	 * prints "(could not log to ...)" to stdout and DROPS the entry, which on a
	 * GUI-subsystem build goes nowhere at all -- an export failing after a folder
	 * move would leave no diagnostics anywhere.
	 *
	 * Re-point the EXISTING object rather than swapping in a new one: the same
	 * shared_ptr is already held by the global dcpomatic_log (dcpomatic.cc's
	 * set_film) and by anything else that took a copy, and those holders would
	 * otherwise keep the old destination.
	 */
	if (auto file_log = dynamic_pointer_cast<FileLog>(_log)) {
		file_log->set_file(file("log"));
	} else {
		/* Constructed with no directory, so the log is a NullLog; now that
		 * there is somewhere to write, give it a real one. */
		_log = make_shared<FileLog>(file("log"));
	}
	set_dirty(true);
}

void
Film::set_name(string n)
{
	if (_name == n) {
		return;
	}

	FilmChangeSignaller ch(this, FilmProperty::NAME);
	_name = n;
}

void
Film::set_use_isdcf_name(bool u)
{
	FilmChangeSignaller ch(this, FilmProperty::USE_ISDCF_NAME);
	_use_isdcf_name = u;
}

void
Film::set_dcp_content_type(DCPContentType const * t)
{
	FilmChangeSignaller ch(this, FilmProperty::DCP_CONTENT_TYPE);
	_dcp_content_type = t;
}


/** @param explicit_user true if this is being set because of
 *  a direct user request, false if it is being done because
 *  DCP-o-matic is guessing the best container to use.
 */
void
Film::set_container(Ratio c, bool explicit_user)
{
	FilmChangeSignaller ch(this, FilmProperty::CONTAINER);
	_container = c;

	if (explicit_user) {
		_user_explicit_container = true;
	}
}


/** @param explicit_user true if this is being set because of
 *  a direct user request, false if it is being done because
 *  DCP-o-matic is guessing the best resolution to use.
 */
void
Film::set_resolution(Resolution r, bool explicit_user)
{
	FilmChangeSignaller ch(this, FilmProperty::RESOLUTION);
	_resolution = r;

	if (explicit_user) {
		_user_explicit_resolution = true;
	}
}


void
Film::set_video_bit_rate(VideoEncoding encoding, int64_t bit_rate)
{
	FilmChangeSignaller ch(this, FilmProperty::VIDEO_BIT_RATE);
	_video_bit_rate[encoding] = bit_rate;
}

/** @param f New frame rate.
 *  @param user_explicit true if this comes from a direct user instruction, false if it is from
 *  DCP-o-matic being helpful.
 */
void
Film::set_video_frame_rate(int f, bool user_explicit)
{
	if (_video_frame_rate == f) {
		return;
	}

	FilmChangeSignaller ch(this, FilmProperty::VIDEO_FRAME_RATE);
	_video_frame_rate = f;
	if (user_explicit) {
		_user_explicit_video_frame_rate = true;
	}
}

int
Film::minimum_audio_channels() const
{
	int min = 2;
	if (_audio_processor) {
		min = std::max(min, _audio_processor->out_channels());
	}
	if (contains_atmos_content()) {
		min = std::max(min, 14);
	}
	if (min % 2 == 1) {
		++min;
	}
	return min;
}


void
Film::set_audio_channels(int c)
{
	/* Raise, never silently narrow below the processor/ATMOS floor: the
	 * smart-centre upmixer's mono leg lives at channel index 2, so a
	 * 2-channel film under that processor drops a centre-only mono source's
	 * ENTIRE signal with no error anywhere.  Say it loudly when the floor
	 * bites, so a narrowed count is corrected visibly rather than ignored. */
	auto const floor = minimum_audio_channels();
	if (c < floor) {
		LOG_GENERAL(N_("Film: audio channels raised from {} to {}; below that the "
			       "film's audio processor has no room for its output and "
			       "mapped content would be silently lost."),
			    c, floor);
		c = floor;
	}
	FilmChangeSignaller ch(this, FilmProperty::AUDIO_CHANNELS);
	_audio_channels = c;
}

void
Film::set_three_d(bool t)
{
	FilmChangeSignaller ch(this, FilmProperty::THREE_D);
	_three_d = t;

	if (_three_d && _two_d_version_of_three_d) {
		set_two_d_version_of_three_d(false);
	}
}

void
Film::set_interop(bool i, bool user_explicit)
{
	FilmChangeSignaller ch(this, FilmProperty::INTEROP);
	_interop = i;

	if (user_explicit) {
		_user_explicit_interop = true;
	}
}


void
Film::set_video_encoding(VideoEncoding encoding)
{
	FilmChangeSignaller ch(this, FilmProperty::VIDEO_ENCODING);
	_video_encoding = encoding;
	check_settings_consistency();
}


void
Film::set_smpte_profile(dcp::Profile profile)
{
	FilmChangeSignaller ch(this, FilmProperty::SMPTE_PROFILE);
	_smpte_profile = profile;
}


void
Film::set_audio_processor(AudioProcessor const * processor)
{
	if (processor == _audio_processor) {
		return;
	}

	FilmChangeSignaller ch1(this, FilmProperty::AUDIO_PROCESSOR);
	FilmChangeSignaller ch2(this, FilmProperty::AUDIO_CHANNELS);
	_audio_processor = processor;

	if (processor) {
		/* Make sure the film has enough channels for this processor's output
		 * (e.g. the smart-centre upmixer needs a discrete Centre slot at
		 * index 2), and reset every content's routing to the processor's own
		 * default.  Without this, content whose mapping was computed for the
		 * PREVIOUS processor (or no processor at all) keeps routing to
		 * indices the new processor never reads -- for a mono stream, whose
		 * no-processor default routes it straight to the DCP's Centre
		 * channel, that silences the ENTIRE mix once a processor that only
		 * reads channels 0/1 is selected, with no error shown anywhere.
		 * Doing the reset here (rather than ad-hoc in individual callers,
		 * e.g. the GPU export menu item) means every caller -- the DCP audio
		 * panel's processor dropdown included -- gets it for free. */
		auto min_channels = minimum_audio_channels();
		if (_audio_channels < min_channels) {
			_audio_channels = min_channels;
		}
		for (auto content: _playlist->content()) {
			if (content->audio) {
				auto mapping = content->audio->mapping();
				mapping.make_default(processor);
				content->audio->set_mapping(mapping);
			}
		}
	}
}

void
Film::set_reel_type(ReelType t)
{
	FilmChangeSignaller ch(this, FilmProperty::REEL_TYPE);
	_reel_type = t;
}

/** @param r Desired reel length in bytes */
void
Film::set_reel_length(int64_t r)
{
	FilmChangeSignaller ch(this, FilmProperty::REEL_LENGTH);
	_reel_length = r;
}


void
Film::set_custom_reel_boundaries(vector<DCPTime> boundaries)
{
	FilmChangeSignaller ch(this, FilmProperty::CUSTOM_REEL_BOUNDARIES);
	std::sort(boundaries.begin(), boundaries.end());
	_custom_reel_boundaries = std::move(boundaries);
}


void
Film::set_reuse_behaviour(ReuseBehaviour behaviour)
{
	FilmChangeSignaller ch(this, FilmProperty::REUSE_BEHAVIOUR);
	_reuse_behaviour = behaviour;
}

void
Film::signal_change(ChangeType type, int p)
{
	signal_change(type, static_cast<FilmProperty>(p));
}

void
Film::signal_change(ChangeType type, FilmProperty p)
{
	if (type == ChangeType::DONE) {
		set_dirty(true);

		if (p == FilmProperty::CONTENT) {
			if (!_user_explicit_video_frame_rate) {
				set_video_frame_rate(best_video_frame_rate(), false);
			}
		}

		emit(boost::bind(boost::ref(Change), type, p));

		if (p == FilmProperty::VIDEO_FRAME_RATE || p == FilmProperty::SEQUENCE) {
			/* We want to call Playlist::maybe_sequence but this must happen after the
			   main signal emission (since the butler will see that emission and un-suspend itself).
			*/
			emit(boost::bind(&Playlist::maybe_sequence, _playlist.get(), shared_from_this()));
		}
	} else {
		Change(type, p);
	}
}

void
Film::set_isdcf_date_today()
{
	_isdcf_date = boost::gregorian::day_clock::local_day();
}


void
Film::set_isdcf_date(boost::gregorian::date date)
{
	_isdcf_date = std::move(date);
}


boost::filesystem::path
Film::j2c_path(int reel, Frame frame, Eyes eyes, bool tmp) const
{
	boost::filesystem::path p;
	p /= "j2c";
	p /= video_identifier();

	char buffer[256];
	snprintf(buffer, sizeof(buffer), "%08d_%08" PRId64, reel, frame);
	string s(buffer);

	if (eyes == Eyes::LEFT) {
		s += ".L";
	} else if (eyes == Eyes::RIGHT) {
		s += ".R";
	}

	s += ".j2c";

	if (tmp) {
		s += ".tmp";
	}

	p /= s;
	return file(p);
}


/** Find all the DCPs in our directory that can be dcp::DCP::read() and return details of their CPLs.
 *  The list will be returned in reverse order of timestamp (i.e. most recent first).
 */
vector<dcp::CPLSummary>
Film::cpls() const
{
	if (!directory()) {
		return {};
	}

	vector<dcp::CPLSummary> out;

	auto const dir = directory().get();
	for (auto const& item: dcp::filesystem::directory_iterator(dir)) {
		if (
			dcp::filesystem::is_directory(item) &&
			item.path().filename() != "j2c" && item.path().filename() != "video" && item.path().filename() != info_dir && item.path().filename() != "analysis"
			) {

			try {
				dcp::DCP dcp(item.path());
				for (auto cpl: dcp.cpl_summaries()) {
					out.push_back(cpl);
				}
			} catch (...) {}
		}
	}

	sort(out.begin(), out.end(), [](dcp::CPLSummary const& a, dcp::CPLSummary const& b) {
		return a.last_write_time > b.last_write_time;
	});

	return out;
}

void
Film::set_encrypt_picture(bool e)
{
	FilmChangeSignaller ch(this, FilmProperty::ENCRYPT_PICTURE);
	_encrypt_picture = e;
}


void
Film::set_encrypt_sound(bool e)
{
	FilmChangeSignaller ch(this, FilmProperty::ENCRYPT_SOUND);
	_encrypt_sound = e;
}


void
Film::set_encrypt_text(bool e)
{
	FilmChangeSignaller ch(this, FilmProperty::ENCRYPT_TEXT);
	_encrypt_text = e;
}


ContentList
Film::content() const
{
	return _playlist->content();
}

/** @param content Content to add.
 *  @param disable_audio_analysis true to never do automatic audio analysis, even if it is enabled in configuration.
 */
void
Film::examine_and_add_content(vector<shared_ptr<Content>> const& content, bool disable_audio_analysis)
{
	if (content.empty()) {
		return;
	}

	if (dynamic_pointer_cast<FFmpegContent>(content[0]) && _directory) {
		run_ffprobe(content[0]->path(0), file("ffprobe.log"));
	}

	auto j = make_shared<ExamineContentJob>(content, false);
#ifdef DCPOMATIC_SLANG
	/* Remembered for started_examine_job(). */
	_examine_jobs.push_back(j);
#endif

	vector<weak_ptr<Content>> weak_content;
	for (auto i: content) {
		weak_content.push_back(i);
	}

	_job_connections.push_back(
		j->Finished.connect(bind(&Film::maybe_add_content, this, weak_ptr<Job>(j), weak_content, disable_audio_analysis))
		);

	JobManager::instance()->add(j);
}

void
Film::maybe_add_content(weak_ptr<Job> j, vector<weak_ptr<Content>> const& weak_content, bool disable_audio_analysis)
{
	auto job = j.lock();
	if (!job || !job->finished_ok()) {
		return;
	}

	vector<shared_ptr<Content>> content;
	for (auto i: weak_content) {
		if (auto c = i.lock()) {
			content.push_back(c);
		}
	}

	if (content.empty()) {
		return;
	}

	add_content(content);

#ifdef DCPOMATIC_SLANG
	maybe_match_source_bitrate();
	maybe_smart_center_upmix();
	maybe_analyse_audio_gain();
#endif

	bool const analyse_audio = Config::instance()->automatic_audio_analysis()
#ifdef DCPOMATIC_SLANG
		/* The Slang path measures the peak it actually needs on the GPU
		 * (SlangAudioAnalyseJob, which writes nothing: the gain goes into
		 * the film itself), so this CPU analysis exists only for the
		 * surfaces that read its cache file -- the full interface's Audio
		 * dialog and TextPanel, and the pre-export hints dialog.
		 *
		 * Not in the simplified interface, though: none of those surfaces
		 * is on that screen, so the cache would be minutes of CPU at
		 * import time for nothing.  The hints dialog runs its own pass
		 * when the file is missing (Hints::scan_content ->
		 * check_loudness) and writes it then, into the project folder the
		 * user picked before this content was even added
		 * (SlangSimplePanel::ensure_film); `automatic_audio_analysis`
		 * defaults to false upstream, so that is the normal DCP-o-matic
		 * path, not a degraded one.  slang_path_enabled(), not the box on its
		 * own: DCPOMATIC_SLANG=0 turns the whole integration off, and the test
		 * suite relies on that. */
		|| ((slang_path_enabled() && Config::instance()->slang().auto_gain) && !Config::instance()->slang().simple_ui)
#endif
		;

	for (auto i: content) {
		if (analyse_audio && !disable_audio_analysis) {
			if (i->audio) {
				auto playlist = make_shared<Playlist>();
				playlist->add(shared_from_this(), i);
				boost::signals2::connection c;
				JobManager::instance()->analyse_audio(
					shared_from_this(), playlist, false, c, bind(&Film::audio_analysis_finished, this)
					);
				_audio_analysis_connections.push_back(c);
			}
		}
	}
}


void
Film::add_content(vector<shared_ptr<Content>> const& content)
{
	bool any_atmos = false;
	bool mapped_to_seven_one = false;

	for (auto c: content) {
		c->prepare_for_add_to_film(shared_from_this());

		if (_template_film) {
			/* Take settings from the first piece of content of c's type in _template */
			for (auto i: _template_film->content()) {
				c->take_settings_from(i);
			}
		}

		if (c->atmos) {
			any_atmos = true;
		}

		if (c->audio) {
			for (auto stream: c->audio->streams()) {
				if (auto ffmpeg_stream = dynamic_pointer_cast<FFmpegAudioStream>(stream)) {
					if (channel_layout_equals(ffmpeg_stream->channel_layout, AV_CHANNEL_LAYOUT_7POINT1)) {
						/* We deliberately treated this file as 7.1 so make sure we have enough
						 * film channels so we can see the result of the mapping.
						 */
						mapped_to_seven_one = true;
					}
				}
			}
		}
	}

	_playlist->add_at_end(shared_from_this(), content);
	maybe_set_container_and_resolution();
	maybe_set_interop();

	if (mapped_to_seven_one && _audio_channels < 12) {
		set_audio_channels(12);
	}

	if (any_atmos) {
		if (_audio_channels < 14) {
			set_audio_channels(14);
		}
		set_interop(false);
	}
}


#ifdef DCPOMATIC_SLANG
/** Kick off a background probe of the film's current source content, so
 *  the JPEG2000 bit rate tracks each newly-imported video automatically
 *  instead of only when the user explicitly runs "Make DCP using GPU".
 *  Mirrors that menu action's own probe (dcpomatic.cc); this is the
 *  content-add-time equivalent, called from maybe_add_content() once the
 *  new content is actually in the playlist.
 */
void
Film::maybe_match_source_bitrate()
{
	/* slang_path_enabled() rather than the box on its own at this and the
	 * two maybe_* gates below: the env switch overrides the config in both
	 * directions (slang_config.h), and DCPOMATIC_SLANG=0 is how the test
	 * suite keeps the integration -- not just the GPU encode path -- off. */
	if (!slang_path_enabled()) {
		return;
	}

	if (!Config::instance()->slang().match_source_bitrate) {
		return;
	}

	auto probe_job = make_shared<SlangBitrateProbeJob>(shared_from_this());
	JobManager::instance()->add(probe_job);
	boost::signals2::connection connection;
	probe_job->when_finished(
		connection, bind(&Film::slang_bitrate_probe_finished, this, _1, weak_ptr<SlangBitrateProbeJob>(probe_job))
		);
	_job_connections.push_back(connection);
}


/** Job no longer knows its film (upstream 2.19 made Job film-less), so the
 *  film keeps the list itself; the Slang simple screen walks JobManager::get()
 *  and asks this to tell its own film's jobs from another window's.
 */
bool
Film::started_examine_job(shared_ptr<const Job> job)
{
	/* Expired entries go as we pass, so the list never grows past this
	 *  session's content adds. */
	_examine_jobs.erase(
		std::remove_if(
			_examine_jobs.begin(), _examine_jobs.end(),
			[](weak_ptr<Job> const& j) { return j.expired(); }
			),
		_examine_jobs.end()
		);
	return std::find_if(
		_examine_jobs.begin(), _examine_jobs.end(),
		[job](weak_ptr<Job> const& j) { return j.lock() == job; }
		) != _examine_jobs.end();
}


/** Finished handler for the probe kicked off by maybe_match_source_bitrate().
 *  Takes the specific job as a bound weak_ptr (rather than a single Film-level
 *  member) so that two probes in flight at once -- two quick, separate content
 *  adds -- can't clobber each other's result.
 */
void
Film::slang_bitrate_probe_finished(Job::Result result, weak_ptr<SlangBitrateProbeJob> weak_job)
{
	if (result != Job::Result::RESULT_OK) {
		return;
	}

	auto job = weak_job.lock();
	if (!job || !job->rate()) {
		return;
	}

	auto const cap = Config::instance()->maximum_video_bit_rate(VideoEncoding::JPEG2000);
	auto const new_rate = slang_floor_cap_round_j2k_bit_rate(*job->rate(), frame_size(), video_frame_rate(), cap);
	set_video_bit_rate(VideoEncoding::JPEG2000, new_rate);
}


/** Give a mono/stereo source the smart-centre L/C/R mix, for the simplified
 *  interface only.
 *
 *  This lives here, and specifically on the line BEFORE
 *  maybe_analyse_audio_gain(), because the upmix changes the mix whose peak
 *  that analysis measures.  Choosing it afterwards (from the UI's own
 *  content-change handler, which is where it started out) measured the wrong
 *  mix and then had to cancel the running analysis and start another -- churn
 *  that is both wasteful and, with the JobManager's one-job-at-a-time
 *  scheduler, a way to leave the queue with a job that never gets picked up.
 *
 *  The full interface makes the same choice at export time instead (see
 *  DOMFrame::jobs_make_dcp_gpu_continue), so gating on simple_ui leaves every
 *  other route -- the CLI included -- behaving exactly as it did.
 */
void
Film::maybe_smart_center_upmix()
{
	auto const slang = Config::instance()->slang();
	if (!slang_path_enabled() || !slang.simple_ui || !slang.smart_center) {
		return;
	}

	/* Before the early return below: a project that already HAS the processor
	 * still needs its mono mapping brought forward (see the method's comment). */
	migrate_smart_center_mono_mapping();

	bool any_audio = false;
	int max_channels = 0;
	for (auto c: content()) {
		if (c->audio) {
			any_audio = true;
			for (auto stream: c->audio->streams()) {
				max_channels = std::max(max_channels, stream->channels());
			}
		}
	}

	if (_audio_processor) {
		/* The film may have outgrown the upmixer; see the method's comment. */
		maybe_retire_smart_center_upmix();
		/* Never override a processor the user (or a template) chose. */
		return;
	}

	if (_slang_smart_center_offered) {
		/* Offered once already and the film has no processor, so the answer was
		 * "none" -- from the DCP audio panel's None entry, which stores exactly
		 * the same nullptr a fresh film has.  Re-offering would not just be
		 * noise: set_audio_processor() resets EVERY content's AudioMapping to
		 * the processor default, so a re-offer triggered by importing a second
		 * file destroys hand-built routing on the file that was already there.
		 */
		return;
	}

	if (!any_audio || max_channels == 0 || max_channels > 2) {
		/* Nothing to decide about yet -- do NOT mark the film as offered, or a
		 * film whose audio arrives in a later import would never get the offer
		 * it is entitled to. */
		return;
	}

	_slang_smart_center_offered = true;

	/* set_audio_processor() resets every content's mapping to the processor's
	 * default and raises the film to the processor's minimum channel count;
	 * widen to a full 5.1 essence so the extracted centre -- and the other 5.1
	 * slots -- have somewhere conformant to land. */
	set_audio_processor(AudioProcessor::from_id("smart-center-upmixer"));
	if (_audio_channels < 6) {
		set_audio_channels(6);
	}
}


/** Retire an auto-installed smart-centre upmixer once the content outgrows it.
 *
 *  The upmixer DERIVES a centre from a mono/stereo pair.  A source that already
 *  has a discrete centre needs nothing derived, and leaving the processor in
 *  place does not merely waste a matrix -- it destroys channels.  The processor
 *  has three input legs (L, R, mono), so SmartCenterUpmixer::
 *  make_audio_mapping_default() routes only inputs 0 and 1 of a wider source;
 *  a 5.1 master's C, LFE, Ls and Rs stay at zero and never reach the DCP, and
 *  the centre that IS delivered is (L+R)/2 of the front pair rather than the
 *  dialogue stem the master carries.  Nothing warned about it: the simplified
 *  interface does not run Hints, and the only cue was four unrouted dots drawn
 *  in the pipeline view's muted colour.
 *
 *  One ordinary sequence reaches it: import a stereo trailer, which installs the
 *  processor, then import the 5.1 master.
 *
 *  ONLY the processor this code installed by itself is removed -- one the user
 *  or a template chose is somebody's decision and is left alone.  The "offered"
 *  flag stays SET afterwards, so this is one-shot in both directions: a later
 *  stereo-only import cannot re-install it and reset everyone's mapping again.
 */
bool
Film::maybe_retire_smart_center_upmix()
{
	if (!_slang_smart_center_offered || !_audio_processor
	    || _audio_processor->id() != "smart-center-upmixer") {
		return false;
	}

	for (auto c: content()) {
		if (!c->audio) {
			continue;
		}
		for (auto stream: c->audio->streams()) {
			if (stream->channels() > 2) {
				set_audio_processor(nullptr);
				return true;
			}
		}
	}

	return false;
}


/** Bring a mono source that predates the upmixer's mono leg (2026-07-25) onto
 *  that leg, where it plays from the centre speaker alone.
 *
 *  The mapping is persisted per content in metadata.xml, so a project analysed
 *  before that change still routes its mono stream to the L and R legs -- the
 *  old default, which runs the STEREO matrix on it: the source plays as an L/R
 *  phantom with only part of it in the centre, and at mix angle 0 with no
 *  centre at all.  Changing the processor's default alone would therefore be
 *  invisible on every existing project, which is exactly the class of silent
 *  no-op the auto-gain digest had.
 *
 *  ONLY the exact old default is rewritten (mono in, both legs at unity,
 *  nothing on the mono leg).  Any other mapping is somebody's deliberate
 *  routing and is left alone.
 *
 *  ONE-SHOT per film (_slang_mono_mapping_migrated).  "Once moved, the pattern
 *  no longer matches" is not enough on its own, because the user can put it
 *  back: mapping mono to both stereo legs at unity is three clicks in the
 *  audio mapping grid, and a deliberate routing -- the L/R phantom above --
 *  that must survive.  Matching on the pattern for ever therefore reverted
 *  that edit -- silently, into metadata.xml -- on every GPU export,
 *  simplified-panel load and content import.
 */
bool
Film::migrate_smart_center_mono_mapping()
{
	if (!_audio_processor || _audio_processor->id() != "smart-center-upmixer") {
		return false;
	}

	if (_slang_mono_mapping_migrated) {
		return false;
	}
	/* Set before the work, and regardless of whether anything matches: the
	 * question this answers is "has this film been through the migration", not
	 * "did the migration change something".  Dirty explicitly -- when nothing
	 * matched there is no content change to do it, and an unsaved flag means the
	 * migration runs again next session, which is the whole defect. */
	_slang_mono_mapping_migrated = true;
	set_dirty(true);

	auto changed = false;
	for (auto c: content()) {
		if (!c->audio) {
			continue;
		}
		auto mapping = c->audio->mapping();
		if (mapping.input_channels() != 1 || mapping.output_channels() <= SmartCenterUpmixer::MONO_INPUT) {
			continue;
		}
		if (mapping.get(0, 0) != 1 || mapping.get(0, 1) != 1 || mapping.get(0, SmartCenterUpmixer::MONO_INPUT) != 0) {
			continue;
		}
		mapping.set(0, 0, 0);
		mapping.set(0, 1, 0);
		mapping.set(0, SmartCenterUpmixer::MONO_INPUT, 1);
		c->audio->set_mapping(mapping);
		changed = true;
	}

	return changed;
}


/** Kick off the GPU audio analysis + auto-gain pre-pass as soon as content is
 *  added (mirroring maybe_match_source_bitrate), so the mix is normalised to
 *  just under -3.5 dBFS on import rather than only at "Make DCP using GPU"
 *  time.  The job applies an ABSOLUTE, idempotent correction (it backs out its
 *  own previously-baked contribution via slang_auto_gain_db()), so running it
 *  now AND again at export never accumulates.  A second content add cancels the
 *  in-flight job and restarts it (the job only mutates gain at the very end of
 *  run(), so a superseded one never reaches the set_gain loop) — two additive
 *  gain jobs racing is the one genuinely unsafe case.
 */
void
Film::maybe_analyse_audio_gain()
{
	if (!slang_path_enabled()) {
		return;
	}

	if (!Config::instance()->slang().auto_gain) {
		return;
	}

	bool any_audio = false;
	for (auto c: content()) {
		if (c->audio) {
			any_audio = true;
			break;
		}
	}
	if (!any_audio) {
		return;
	}

	if (auto existing = _slang_audio_gain_job.lock()) {
		if (!existing->finished()) {
			existing->cancel();
		}
	}

	auto gain_job = make_shared<SlangAudioAnalyseJob>(shared_from_this());
	_slang_audio_gain_job = gain_job;
	JobManager::instance()->add(gain_job);
	boost::signals2::connection connection;
	gain_job->when_finished(
		connection, bind(&Film::slang_audio_gain_finished, this, _1, weak_ptr<SlangAudioAnalyseJob>(gain_job))
		);
	_job_connections.push_back(connection);
}


/** Finished handler for the content-add-time gain job.  The job itself applies
 *  the gain + records slang_auto_gain_db(), so there is nothing to do here on
 *  success; this exists for the bound-weak_ptr race-safety pattern (a cancelled
 *  or superseded job must not act) that mirrors slang_bitrate_probe_finished.
 */
void
Film::slang_audio_gain_finished(Job::Result, weak_ptr<SlangAudioAnalyseJob>)
{
}


void
Film::set_slang_auto_gain(double db, string digest)
{
	/* No FilmProperty / signal: the gain application (AudioContent::set_gain)
	 * that precedes this already marked the film changed, so these fields are
	 * persisted with it; a no-change re-run leaves everything untouched. */
	boost::mutex::scoped_lock lm(_slang_audio_mutex);
	_slang_auto_gain_db = db;
	_slang_audio_digest = digest;
}


/** Record the per-DCP-channel peak/RMS the last GPU audio analysis measured, so
 *  the simplified UI can draw the audio pipeline for a film it did not analyse
 *  in this session.  Like set_slang_auto_gain() this deliberately emits no
 *  FilmProperty change: it is written from the analysis job's own thread
 *  alongside the gain it belongs to, and the gain application that precedes it
 *  has already marked the film changed.  Values are the NATURAL (pre-auto-gain)
 *  levels, linear.
 */
void
Film::set_slang_audio_stats(vector<float> peak, vector<float> rms)
{
	boost::mutex::scoped_lock lm(_slang_audio_mutex);
	_slang_audio_channel_peak = std::move(peak);
	_slang_audio_channel_rms = std::move(rms);
}
#endif


void
Film::maybe_set_container_and_resolution()
{
	/* Get the only piece of video content, if there is only one */
	shared_ptr<VideoContent> video;
	for (auto content: _playlist->content()) {
		if (content->video) {
			if (!video) {
				video = content->video;
			} else {
				/* This is the second video: stop */
				return;
			}
		}
	}

	if (video && video->size()) {
		/* This is the only piece of video content in this Film.  Use it to make a guess for
		 * DCP container size and resolution, unless the user has already explicitly set these
		 * things.
		 */
		if (!_user_explicit_container) {
			if (video->size()->ratio() > 2.3) {
				set_container(Ratio::from_id("239"), false);
			} else {
				set_container(Ratio::from_id("185"), false);
			}
		}

		if (!_user_explicit_resolution) {
			if (video->size_after_crop()->width > 2048 || video->size_after_crop()->height > 1080) {
				set_resolution(Resolution::FOUR_K, false);
			} else {
				set_resolution(Resolution::TWO_K, false);
			}
		}
	}
}


void
Film::maybe_set_interop()
{
	shared_ptr<DCPContent> dcp;
	for (auto content: _playlist->content()) {
		if (auto test = dynamic_pointer_cast<DCPContent>(content)) {
			if (!dcp) {
				dcp = test;
			} else {
				return;
			}
		}
	}

	if (dcp && !_user_explicit_interop) {
		set_interop(dcp->standard() == dcp::Standard::INTEROP, false);
	}
}


void
Film::remove_content(shared_ptr<Content> c)
{
	_playlist->remove(c);
#ifdef DCPOMATIC_SLANG
	slang_forget_auto_gain_if_no_audio();
#endif
	maybe_set_container_and_resolution();
}

void
Film::move_content_earlier(shared_ptr<Content> c)
{
	_playlist->move_earlier(shared_from_this(), c);
}

void
Film::move_content_later(shared_ptr<Content> c)
{
	_playlist->move_later(shared_from_this(), c);
}

/** @return length of the film from time 0 to the last thing on the playlist,
 *  with a minimum length of 1 second.
 */
DCPTime
Film::length() const
{
	return max(DCPTime::from_seconds(1), _playlist->length(shared_from_this()).ceil(video_frame_rate()));
}

int
Film::best_video_frame_rate() const
{
	/* Don't default to anything above 30fps (make the user select that explicitly) */
	auto best = _playlist->best_video_frame_rate();
	if (best > 30) {
		best /= 2;
	}
	return best;
}

FrameRateChange
Film::active_frame_rate_change(DCPTime t) const
{
	return _playlist->active_frame_rate_change(t, video_frame_rate());
}

void
Film::playlist_content_change(ChangeType type, int p, bool frequent)
{
	switch (p) {
	case ContentProperty::VIDEO_FRAME_RATE:
		signal_change(type, FilmProperty::CONTENT);
		break;
	case AudioContentProperty::STREAMS:
		signal_change(type, FilmProperty::NAME);
		break;
	}

	if (type == ChangeType::DONE) {
		emit(boost::bind(boost::ref(ContentChange), type, p, frequent));
		if (!frequent) {
			check_settings_consistency();
		}
	} else {
		ContentChange(type, p, frequent);
	}

	set_dirty(true);
}

void
Film::playlist_length_change()
{
	LengthChange();
}

void
Film::playlist_change(ChangeType type)
{
	signal_change(type, FilmProperty::CONTENT);
	signal_change(type, FilmProperty::NAME);

	if (type == ChangeType::DONE) {
		check_settings_consistency();
	}

	set_dirty(true);
}


void
Film::check_reel_boundaries_for_atmos()
{
	/* Find Atmos boundaries */
	std::set<dcpomatic::DCPTime> atmos_boundaries;
	for (auto i: content()) {
		if (i->atmos) {
			atmos_boundaries.insert(i->position());
			atmos_boundaries.insert(i->end(shared_from_this()));
		}
	}

	/* Find reel boundaries */
	vector<dcpomatic::DCPTime> reel_boundaries;
	bool first = true;
	for (auto period: reels()) {
		if (first) {
			reel_boundaries.push_back(period.from);
			first = false;
		}
		reel_boundaries.push_back(period.to);
	}

	/* There must be a reel boundary at all the Atmos boundaries */
	auto remake_boundaries = std::any_of(atmos_boundaries.begin(), atmos_boundaries.end(), [&reel_boundaries](dcpomatic::DCPTime time) {
		return std::find(reel_boundaries.begin(), reel_boundaries.end(), time) == reel_boundaries.end();
	});

	if (remake_boundaries) {
		vector<dcpomatic::DCPTime> required_boundaries;
		std::copy_if(atmos_boundaries.begin(), atmos_boundaries.end(), std::back_inserter(required_boundaries), [this](dcpomatic::DCPTime time) {
			return time.get() != 0 && time != length();
		});
		if (!required_boundaries.empty()) {
			set_reel_type(ReelType::CUSTOM);
			set_custom_reel_boundaries(required_boundaries);
		} else {
			set_reel_type(ReelType::SINGLE);
		}
		Message(variant::insert_dcpomatic("{} had to change your reel settings to accommodate the Atmos content"));
	}
}


/** Check for (and if necessary fix) impossible settings combinations, like
 *  video set to being referenced when it can't be.
 */
void
Film::check_settings_consistency()
{
	std::set<int> atmos_rates;
	for (auto i: content()) {
		if (i->atmos) {
			atmos_rates.insert(lrintf(i->atmos->edit_rate().as_float()));
		}
	}

	if (atmos_rates.size() > 1) {
		Message(_("You have more than one piece of Atmos content, and they do not have the same frame rate.  You must remove some Atmos content."));
	} else if (atmos_rates.size() == 1 && *atmos_rates.begin() != video_frame_rate()) {
		set_video_frame_rate(*atmos_rates.begin(), false);
		Message(variant::insert_dcpomatic(_("{} had to change your settings so that the film's frame rate is the same as that of your Atmos content.")));
	}

	if (!atmos_rates.empty()) {
		check_reel_boundaries_for_atmos();
	}

	bool change_made = false;
	for (auto i: content()) {
		auto d = dynamic_pointer_cast<DCPContent>(i);
		if (!d) {
			continue;
		}

		string why_not;
		if (d->reference_video() && !d->can_reference_video(shared_from_this(), why_not)) {
			d->set_reference_video(false);
			change_made = true;
		}
		if (d->reference_audio() && !d->can_reference_audio(shared_from_this(), why_not)) {
			d->set_reference_audio(false);
			change_made = true;
		}
		if (d->reference_atmos() && !d->can_reference_atmos(shared_from_this(), why_not)) {
			d->set_reference_atmos(false);
			change_made = true;
		}
		if (d->reference_text(TextType::OPEN_SUBTITLE) && !d->can_reference_text(shared_from_this(), TextType::OPEN_SUBTITLE, why_not)) {
			d->set_reference_text(TextType::OPEN_SUBTITLE, false);
			change_made = true;
		}
		if (d->reference_text(TextType::CLOSED_CAPTION) && !d->can_reference_text(shared_from_this(), TextType::CLOSED_CAPTION, why_not)) {
			d->set_reference_text(TextType::CLOSED_CAPTION, false);
			change_made = true;
		}
	}

	if (change_made) {
		Message(variant::insert_dcpomatic(_("{} had to change your settings for referring to DCPs as OV.  Please review those settings to make sure they are what you want.")));
	}

	if (reel_type() == ReelType::CUSTOM) {
		auto boundaries = custom_reel_boundaries();
		auto too_late = std::find_if(boundaries.begin(), boundaries.end(), [this](dcpomatic::DCPTime const& time) {
			return time >= length();
		});

		if (too_late != boundaries.end()) {
			if (std::distance(too_late, boundaries.end()) > 1) {
				Message(variant::insert_dcpomatic(_("{} had to remove some of your custom reel boundaries as they no longer lie within the film.")));
			} else {
				Message(variant::insert_dcpomatic(_("{} had to remove one of your custom reel boundaries as it no longer lies within the film.")));
			}
			boundaries.erase(too_late, boundaries.end());
			set_custom_reel_boundaries(boundaries);
		}
	}

	auto const hd = Ratio::from_id("178");

	if (video_encoding() == VideoEncoding::MPEG2) {
		if (container() != hd || resolution() == Resolution::FOUR_K) {
			set_container(hd);
			set_resolution(Resolution::TWO_K);
			Message(_("DCP-o-matic had to set your container to 1920x1080 as it's the only one that can be used with MPEG2 encoding."));
		}
		if (three_d()) {
			set_three_d(false);
			Message(_("DCP-o-matic had to set your film to 2D as 3D is not yet supported with MPEG2 encoding."));
		}
	} else if (container() == hd && !Config::instance()->allow_any_container()) {
		set_container(Ratio::from_id("185"));
		Message(_("DCP-o-matic set your container to DCI Flat as it was previously 1920x1080 and that is not a standard ratio with JPEG2000 encoding."));
	}
}

void
Film::playlist_order_changed()
{
	/* XXX: missing PENDING */
	signal_change(ChangeType::DONE, FilmProperty::CONTENT_ORDER);
}


void
Film::set_sequence(bool s)
{
	if (s == _sequence) {
		return;
	}

	FilmChangeSignaller cc(this, FilmProperty::SEQUENCE);
	_sequence = s;
	_playlist->set_sequence(s);
}

/** @return Size of the largest possible image in whatever resolution we are using */
dcp::Size
Film::full_frame() const
{
	switch (_resolution) {
	case Resolution::TWO_K:
		return dcp::Size(2048, 1080);
	case Resolution::FOUR_K:
		return dcp::Size(4096, 2160);
	}

	DCPOMATIC_ASSERT(false);
	return {};
}

/** @return Size of the frame */
dcp::Size
Film::frame_size() const
{
	return fit_ratio_within(container().ratio(), full_frame());
}


/** @return Area of Film::frame_size() that contains picture rather than pillar/letterboxing */
dcp::Size
Film::active_area() const
{
	auto const frame = frame_size();
	dcp::Size active;

	for (auto i: content()) {
		auto dcp = dynamic_pointer_cast<DCPContent>(i);
		if (dcp && dcp->main_picture_active_area()) {
			auto area = dcp->main_picture_active_area();
			active.width = max(active.width, area->width);
			active.height = max(active.height, area->height);
		} else if (i->video) {
			if (auto s = i->video->scaled_size(frame)) {
				active.width = max(active.width, s->width);
				active.height = max(active.height, s->height);
			}
		}
	}

	return active;
}


/*  @param cpl_file CPL filename.
 *  @param from KDM from time expressed as a local time with an offset from UTC.
 *  @param until KDM to time expressed as a local time with an offset from UTC.
 */
dcp::DecryptedKDM
Film::make_kdm(boost::filesystem::path cpl_file, dcp::LocalTime from, dcp::LocalTime until) const
{
	if (!encrypted()) {
		throw runtime_error(_("Cannot make a KDM as this project is not encrypted."));
	}

	auto cpl = make_shared<dcp::CPL>(cpl_file);

	/* Find keys that have been added to imported, encrypted DCP content */
	list<dcp::DecryptedKDMKey> imported_keys;
	for (auto i: content()) {
		auto d = dynamic_pointer_cast<DCPContent>(i);
		if (d && d->kdm()) {
			dcp::DecryptedKDM kdm(d->kdm().get(), Config::instance()->decryption_chain()->key().get());
			auto keys = kdm.keys();
			copy(keys.begin(), keys.end(), back_inserter(imported_keys));
		}
	}

	map<shared_ptr<const dcp::ReelFileAsset>, dcp::Key> keys;

	for (auto asset: cpl->reel_file_assets()) {
		if (!asset->encrypted()) {
			continue;
		}

		/* Get any imported key for this ID */
		bool done = false;
		for (auto const& k: imported_keys) {
			if (k.id() == asset->key_id().get()) {
				LOG_GENERAL("Using imported key for {}", asset->key_id().get());
				keys[asset] = k.key();
				done = true;
			}
		}

		if (!done) {
			/* No imported key; it must be an asset that we encrypted */
			LOG_GENERAL("Using our own key for {}", asset->key_id().get());
			keys[asset] = key();
		}
	}

	return dcp::DecryptedKDM(
		cpl->id(), keys, from, until, cpl->content_title_text(), cpl->content_title_text(), dcp::LocalTime().as_string()
		);
}


/** @return The approximate disk space required to encode a DCP of this film with the
 *  current settings, in bytes.
 */
uint64_t
Film::required_disk_space() const
{
	return _playlist->required_disk_space(shared_from_this(), video_bit_rate(video_encoding()), audio_channels(), audio_frame_rate());
}

/** This method checks the disk that the Film is on and tries to decide whether or not
 *  there will be enough space to make a DCP for it.  If so, true is returned; if not,
 *  false is returned and required and available are filled in with the amount of disk space
 *  required and available respectively (in GB).
 *
 *  Note: the decision made by this method isn't, of course, 100% reliable.
 */
bool
Film::should_be_enough_disk_space(double& required, double& available) const
{
	DCPOMATIC_ASSERT(directory());
	required = required_disk_space() / 1073741824.0f;
	available = dcp::filesystem::space(*directory()).available / 1073741824.0f;
	return (available - required) > 1;
}

/** @return The names of the channels that audio contents' outputs are passed into;
 *  this is either the DCP or a AudioProcessor.
 */
vector<NamedChannel>
Film::audio_output_channel_names() const
{
	if (audio_processor()) {
		vector<NamedChannel> channels;
		for (auto input: audio_processor()->input_names()) {
			if (input.index < audio_channels()) {
				channels.push_back(input);
			}
		}
		return channels;
	}

	DCPOMATIC_ASSERT(MAX_DCP_AUDIO_CHANNELS == 16);

	vector<NamedChannel> n;

	for (int i = 0; i < audio_channels(); ++i) {
		if (Config::instance()->use_all_audio_channels() || (i != 8 && i != 9 && i != 15)) {
			n.push_back(NamedChannel(short_audio_channel_name(i), i));
		}
	}

	return n;
}


string
Film::audio_output_name() const
{
	if (audio_processor()) {
		return fmt::format(_("DCP (via {})"), audio_processor()->name());
	}

	return _("DCP");
}


void
Film::repeat_content(ContentList c, int n)
{
	_playlist->repeat(shared_from_this(), c, n);
}

void
Film::remove_content(ContentList c)
{
	_playlist->remove(c);
#ifdef DCPOMATIC_SLANG
	slang_forget_auto_gain_if_no_audio();
#endif
	maybe_set_container_and_resolution();
}


#ifdef DCPOMATIC_SLANG
/** slang_auto_gain_db() describes a gain baked into content that may have just
 *  been removed.  A surviving value is backed out of the NEXT analysis as if it
 *  were still applied, so the natural peak that analysis reports -- and the
 *  absolute gain it stores -- drift by that amount, compounding on every
 *  remove/add cycle: remove a -30 dBFS source, add a -1 dBFS one, and the jobs
 *  panel claims "mix peaked at -27.5 dB, gain increased by 24.0 dB" (in the
 *  success colour) for a run that in fact REDUCED the mix. Nothing is left to
 *  back out once no audio content remains, so forget it.
 *
 *  This is not the same case as the digest changing (a trim, a gain edit): there
 *  the content -- and the gain baked into it -- is still present, which is why
 *  SlangAudioAnalyseJob's idempotency depends on the value surviving that.
 */
void
Film::slang_forget_auto_gain_if_no_audio()
{
	for (auto i: _playlist->content()) {
		if (i->audio) {
			return;
		}
	}

	/* Stop any analysis still running on the mix that has just gone.  It samples
	 * the content list once at the top of run() and then calls
	 * set_slang_auto_gain()/set_slang_audio_stats() unconditionally at the end,
	 * so a job left running would re-record the very gain and digest being
	 * cleared here -- for content that no longer exists, and with its per-content
	 * gain loop applying it to nothing.  cancel() lands promptly because
	 * SlangAudioAnalyseJob::analyse() calls set_progress() per Player callback,
	 * which is an interruption point.
	 */
	if (auto existing = _slang_audio_gain_job.lock()) {
		if (!existing->finished()) {
			existing->cancel();
		}
		_slang_audio_gain_job.reset();
	}

	boost::mutex::scoped_lock lm(_slang_audio_mutex);
	_slang_auto_gain_db = 0;
	_slang_audio_digest.clear();
	_slang_audio_channel_peak.clear();
	_slang_audio_channel_rms.clear();
}
#endif

void
Film::audio_analysis_finished()
{
	/* XXX */
}


vector<DCPTime>
Film::required_reel_boundaries() const
{
	/* These splits must exist as we're referring to something from a DCP, and there's no
	 * way to do that unless we use the DCP's reel starts.
	 */
	vector<DCPTime> required;
	for (auto c: content()) {
		if (auto dcp = dynamic_pointer_cast<DCPContent>(c)) {
			if (dcp->reference_anything()) {
				for (auto split: dcp->reel_split_points(shared_from_this())) {
					if (split != DCPTime{}) {
						required.push_back(split);
					}
				}
			}
		}
	}
	std::sort(required.begin(), required.end());
	return required;
}


vector<DCPTimePeriod>
Film::reels() const
{
	vector<DCPTimePeriod> periods;
	auto const len = length();

	auto const required = required_reel_boundaries();

	switch (reel_type()) {
	case ReelType::SINGLE:
		periods.emplace_back(DCPTime(), len);
		break;
	case ReelType::BY_VIDEO_CONTENT:
	{
		/* Collect all reel boundaries */
		list<DCPTime> split_points;
		split_points.push_back(DCPTime());
		split_points.push_back(len);
		for (auto c: content()) {
			if (c->video) {
				for (auto t: c->reel_split_points(shared_from_this())) {
					split_points.push_back(t);
				}
				split_points.push_back(c->end(shared_from_this()));
			}
		}

		split_points.sort();
		split_points.unique();

		/* Make them into periods, coalescing any that are less than 1 second long */
		optional<DCPTime> last;
		for (auto t: split_points) {
			if (last && (t - *last) >= DCPTime::from_seconds(1)) {
				/* Period from *last to t is long enough; use it and start a new one */
				periods.emplace_back(*last, t);
				last = t;
			} else if (!last) {
				/* That was the first time, so start a new period */
				last = t;
			}
		}

		if (!periods.empty()) {
			periods.back().to = split_points.back();
		}
		break;
	}
	case ReelType::BY_LENGTH:
	{
		DCPTime current;
		auto next_required = required.begin();

		/* Integer-divide reel length by the size of one frame to give the number of frames per reel,
		 * making sure we don't go less than 1s long.
		 */
		Frame const reel_in_frames = max(_reel_length / ((video_bit_rate(video_encoding()) / video_frame_rate()) / 8), static_cast<Frame>(video_frame_rate()));
		while (current < len) {
			/* Here's where we'd go in an ideal world */
			DCPTime end = min(len, current + DCPTime::from_frames(reel_in_frames, video_frame_rate()));
			if (next_required != required.end()) {
				/* We have to put a boundary at *next_required, otherwise we'll miss it */
				bool const must_use_required = *next_required < end;
				/* The next required is a bit beyond our ideal place, so stretch it */
				bool const stretch = DCPTime(*next_required - end).frames_round(video_frame_rate()) < reel_in_frames / 4;
				if (must_use_required || stretch) {
					end = *next_required;
					++next_required;
				}
			}
			periods.emplace_back(current, end);
			current = end;
		}
		break;
	}
	case ReelType::CUSTOM:
	{
		/* Merge _custom_reel_boundaries and the required boundaries */
		DCPTimePeriod current;
		auto i = _custom_reel_boundaries.begin();
		auto j = required.begin();
		while (i != _custom_reel_boundaries.end() || j != required.end()) {
			DCPTime boundary;
			if (i == _custom_reel_boundaries.end()) {
				boundary = *j;
				++j;
			} else if (j == required.end()) {
				boundary = *i;
				++i;
			} else if (*i < *j) {
				boundary = *i;
				++i;
			} else {
				boundary = *j;
				++j;
			}
			if (boundary != current.from) {
				current.to = boundary;
				periods.push_back(current);
				current.from = boundary;
			}
		}
		current.to = len;
		periods.push_back(current);
		break;
	}
	}

	return periods;
}


/** @param period A period within the DCP
 *  @return Name of the content which most contributes to the given period.
 */
string
Film::content_summary(DCPTimePeriod period) const
{
	return _playlist->content_summary(shared_from_this(), period);
}

void
Film::use_template(optional<string> name)
{
	_template_film = std::make_shared<Film>(optional<boost::filesystem::path>());
	if (name) {
		_template_film->read_metadata(Config::instance()->template_read_path(*name));
	} else {
		_template_film->read_metadata(Config::instance()->default_template_read_path());
	}
	_use_isdcf_name = _template_film->_use_isdcf_name;
	_dcp_content_type = _template_film->_dcp_content_type;
	_container = _template_film->_container;
	_resolution = _template_film->_resolution;
	for (auto encoding: { VideoEncoding::JPEG2000, VideoEncoding::MPEG2 }) {
		_video_bit_rate[encoding] = std::min(_template_film->_video_bit_rate[encoding], Config::instance()->maximum_video_bit_rate(encoding));
	}
	_video_frame_rate = _template_film->_video_frame_rate;
	_encrypt_picture = _template_film->_encrypt_picture;
	_encrypt_sound = _template_film->_encrypt_sound;
	_encrypt_text = _template_film->_encrypt_text;
	_audio_channels = _template_film->_audio_channels;
	_sequence = _template_film->_sequence;
	_three_d = _template_film->_three_d;
	_interop = _template_film->_interop;
	_audio_processor = _template_film->_audio_processor;
	_reel_type = _template_film->_reel_type;
	_reel_length = _template_film->_reel_length;
	_chain = _template_film->_chain;
	_distributor = _template_film->_distributor;
	/* _facility and _studio are deliberately NOT copied from the template, for
	 * the same reason _audio_language never has been: they are seeded fresh
	 * from Config in the constructor (Config::default_facility()/default_studio()),
	 * and the "no template chosen" case reads a cached default.xml that was
	 * snapshotted once, the first time any film was ever made in this config
	 * profile -- overwriting the constructor's live Config read with it would
	 * silently freeze out any later change to the Preferences default. */
	_territory_type = _template_film->_territory_type;
	_release_territory = _template_film->_release_territory;
}

pair<double, double>
Film::speed_up_range(int dcp_frame_rate) const
{
	return _playlist->speed_up_range(dcp_frame_rate);
}


void
Film::copy_from(shared_ptr<const Film> film, std::function<void (float)> set_progress)
{
	read_metadata(film->file(metadata_file));

	auto old_assets = film->read_remembered_assets();
	auto new_assets = std::vector<RememberedAsset>{};

	/* Find source film's remembered assets that still exist and copy them to our new film */
	for (auto path: dcp::filesystem::recursive_directory_iterator(*film->directory())) {
		auto iter = std::find_if(old_assets.begin(), old_assets.end(), [path](RememberedAsset const& asset) {
			return asset.filename() == path.path().filename();
		});
		if (iter != old_assets.end()) {
			copy_in_bits(path, assets_path() / path.path().filename(), set_progress);
			new_assets.push_back({path.path().filename(), iter->period(), iter->identifier()});
		}
	}

	write_remembered_assets(new_assets);

	/* To use the assets we also need the info files */
	for (auto path: dcp::filesystem::directory_iterator(film->dir(info_dir))) {
		dcp::filesystem::copy_file(path.path(), dir(info_dir) / path.path().filename());
	}
}


vector<shared_ptr<DCPContent>>
Film::dcp_video_references() const
{
	vector<shared_ptr<DCPContent>> references;
	for (auto content: _playlist->content()) {
		auto dcp = dynamic_pointer_cast<DCPContent>(content);
		if (dcp && dcp->reference_video()) {
			references.push_back(dcp);
		}
	}
	return references;
}


vector<shared_ptr<DCPContent>>
Film::dcp_audio_references() const
{
	vector<shared_ptr<DCPContent>> references;
	for (auto content: _playlist->content()) {
		auto dcp = dynamic_pointer_cast<DCPContent>(content);
		if (dcp && dcp->reference_audio()) {
			references.push_back(dcp);
		}
	}
	return references;
}


bool
Film::contains_atmos_content() const
{
	auto const content = _playlist->content();
	return std::any_of(content.begin(), content.end(), [](shared_ptr<const Content> content) { return static_cast<bool>(content->atmos); });
}


list<DCPTextTrack>
Film::closed_text_tracks() const
{
	list<DCPTextTrack> tt;
	for (auto i: content()) {
		for (auto text: i->text) {
			/* XXX: Empty DCPTextTrack ends up being a magic value here - the "unknown" or "not specified" track */
			auto dtt = text->dcp_track().get_value_or(DCPTextTrack());
			if (!is_open(text->type()) && find(tt.begin(), tt.end(), dtt) == tt.end()) {
				tt.push_back(dtt);
			}
		}
	}

	return tt;
}

void
Film::set_marker(dcp::Marker type, DCPTime time)
{
	FilmChangeSignaller ch(this, FilmProperty::MARKERS);
	_markers[type] = time;
}


void
Film::unset_marker(dcp::Marker type)
{
	FilmChangeSignaller ch(this, FilmProperty::MARKERS);
	_markers.erase(type);
}


void
Film::clear_markers()
{
	FilmChangeSignaller ch(this, FilmProperty::MARKERS);
	_markers.clear();
}


void
Film::set_ratings(vector<dcp::Rating> r)
{
	FilmChangeSignaller ch(this, FilmProperty::RATINGS);
	_ratings = r;
}

void
Film::set_content_versions(vector<string> v)
{
	FilmChangeSignaller ch(this, FilmProperty::CONTENT_VERSIONS);
	_content_versions = v;
}


void
Film::set_name_language(dcp::LanguageTag lang)
{
	FilmChangeSignaller ch(this, FilmProperty::NAME_LANGUAGE);
	_name_language = lang;
}


void
Film::set_release_territory(optional<dcp::LanguageTag::RegionSubtag> region)
{
	FilmChangeSignaller ch(this, FilmProperty::RELEASE_TERRITORY);
	_release_territory = region;
}


void
Film::set_status(dcp::Status s)
{
	FilmChangeSignaller ch(this, FilmProperty::STATUS);
	_status = s;
}


void
Film::set_version_number(int v)
{
	FilmChangeSignaller ch(this, FilmProperty::VERSION_NUMBER);
	_version_number = v;
}


void
Film::set_chain(optional<string> c)
{
	FilmChangeSignaller ch(this, FilmProperty::CHAIN);
	_chain = c;
}


void
Film::set_distributor(optional<string> d)
{
	FilmChangeSignaller ch(this, FilmProperty::DISTRIBUTOR);
	_distributor = d;
}


void
Film::set_full_content_title_text(optional<string> t)
{
	FilmChangeSignaller ch(this, FilmProperty::FULL_CONTENT_TITLE_TEXT);
	_full_content_title_text = t;
}


void
Film::set_luminance(optional<dcp::Luminance> l)
{
	FilmChangeSignaller ch(this, FilmProperty::LUMINANCE);
	_luminance = l;
}


void
Film::set_facility(optional<string> f)
{
	FilmChangeSignaller ch(this, FilmProperty::FACILITY);
	_facility = f;
}


void
Film::set_studio(optional<string> s)
{
	FilmChangeSignaller ch(this, FilmProperty::STUDIO);
	_studio = s;
}


optional<DCPTime>
Film::marker(dcp::Marker type) const
{
	auto i = _markers.find(type);
	if (i == _markers.end()) {
		return {};
	}
	return i->second;
}


/** Add FFOC and LFOC markers to a list if they are not already there */
void
Film::add_ffoc_lfoc(Markers& markers) const
{
	if (markers.find(dcp::Marker::FFOC) == markers.end()) {
		markers[dcp::Marker::FFOC] = dcpomatic::DCPTime::from_frames(1, video_frame_rate());
	}

	if (markers.find(dcp::Marker::LFOC) == markers.end()) {
		markers[dcp::Marker::LFOC] = length() - DCPTime::from_frames(1, video_frame_rate());
	}
}


void
Film::set_temp_version(bool t)
{
	FilmChangeSignaller ch(this, FilmProperty::TEMP_VERSION);
	_temp_version = t;
}


void
Film::set_pre_release(bool p)
{
	FilmChangeSignaller ch(this, FilmProperty::PRE_RELEASE);
	_pre_release = p;
}


void
Film::set_red_band(bool r)
{
	FilmChangeSignaller ch(this, FilmProperty::RED_BAND);
	_red_band = r;
}


void
Film::set_two_d_version_of_three_d(bool t)
{
	FilmChangeSignaller ch(this, FilmProperty::TWO_D_VERSION_OF_THREE_D);
	_two_d_version_of_three_d = t;
}


void
Film::set_audio_language(optional<dcp::LanguageTag> language)
{
	FilmChangeSignaller ch(this, FilmProperty::AUDIO_LANGUAGE);
	_audio_language = language;
}


void
Film::set_audio_frame_rate(int rate)
{
	FilmChangeSignaller ch(this, FilmProperty::AUDIO_FRAME_RATE);
	_audio_frame_rate = rate;
}


bool
Film::has_sign_language_video_channel() const
{
	return _audio_channels > static_cast<int>(dcp::Channel::SIGN_LANGUAGE);
}


void
Film::set_sign_language_video_language(optional<dcp::LanguageTag> lang)
{
	FilmChangeSignaller ch(this, FilmProperty::SIGN_LANGUAGE_VIDEO_LANGUAGE);
	_sign_language_video_language = lang;
}


void
Film::set_dirty(bool dirty)
{
	auto const changed = dirty != _dirty;
	_dirty = dirty;
	if (changed) {
		emit(boost::bind(boost::ref(DirtyChange), _dirty));
	}
}


bool
Film::last_written_by_git() const
{
	if (_last_written_by) {
		auto len = std::min(_last_written_by->version.length(), _last_written_by->git.length());
		return _last_written_by->version.substr(0, len) == _last_written_by->git.substr(0, len);
	}

	return false;
}


/** @return true if the metadata was (probably) last written by a version earlier
 *  than the given one; false if it definitely was not.
 */
bool
Film::last_written_by_earlier_than(int major, int minor, int micro) const
{
	if (!_last_written_by) {
		return true;
	}

	vector<string> parts;
	boost::split(parts, _last_written_by->version, boost::is_any_of("."));

	if (parts.size() != 3) {
		/* Not sure what's going on, so let's say it was written by an old version */
		return true;
	}

	if (boost::ends_with(parts[2], "pre")) {
		parts[2] = parts[2].substr(0, parts[2].length() - 3);
	}

	int our_major = dcp::raw_convert<int>(parts[0]);
	int our_minor = dcp::raw_convert<int>(parts[1]);
	int our_micro = dcp::raw_convert<int>(parts[2]);

	if (our_major != major) {
		return our_major < major;
	}

	if (our_minor != minor) {
		return our_minor < minor;
	}

	return our_micro < micro;
}


void
Film::set_territory_type(TerritoryType type)
{
	FilmChangeSignaller ch(this, FilmProperty::TERRITORY_TYPE);
	_territory_type = type;
}


void
Film::set_ui_state(string key, string value)
{
	_ui_state[key] = value;
	write_ui_state();
}


boost::optional<std::string>
Film::ui_state(string key) const
{
	auto iter = _ui_state.find(key);
	if (iter == _ui_state.end()) {
		return {};
	}

	return iter->second;
}


void
Film::write_ui_state() const
{
	auto doc = make_shared<xmlpp::Document>();
	auto root = doc->create_root_node("UI");

	for (auto state: _ui_state) {
		cxml::add_text_child(root, state.first, state.second);
	}

	try {
		doc->write_to_file_formatted(dcp::filesystem::fix_long_path(file(ui_state_file)).string());
	} catch (...) {}
}


void
Film::read_ui_state()
{
	try {
		cxml::Document xml("UI");
		xml.read_file(dcp::filesystem::fix_long_path(file(ui_state_file)));
		for (auto node: xml.node_children()) {
			if (!node->is_text()) {
				_ui_state[node->name()] = node->content();
			}
		}
	} catch (...) {}
}


vector<RememberedAsset>
Film::read_remembered_assets() const
{
	auto const filename = dcp::filesystem::fix_long_path(file(assets_file));

	if (!dcp::filesystem::exists(filename)) {
		return {};
	}

	vector<RememberedAsset> assets;

	try {
		cxml::Document xml("Assets");
		xml.read_file(filename);
		for (auto node: xml.node_children("Asset")) {
			assets.push_back(RememberedAsset(node));
		}
	} catch (std::exception& e) {
		LOG_ERROR("Could not read assets file {} ({})", filename.string(), e.what());
	} catch (...) {
		LOG_ERROR("Could not read assets file {}", filename.string());
	}

	return assets;
}


void
Film::write_remembered_assets(vector<RememberedAsset> const& assets) const
{
	auto doc = make_shared<xmlpp::Document>();
	auto root = doc->create_root_node("Assets");

	for (auto asset: assets) {
		asset.as_xml(cxml::add_child(root, "Asset"));
	}

	try {
		doc->write_to_file_formatted(dcp::filesystem::fix_long_path(file(assets_file)).string());
	} catch (std::exception& e) {
		LOG_ERROR("Could not write assets file {} ({})", file(assets_file).string(), e.what());
	} catch (...) {
		LOG_ERROR("Could not write assets file {}", file(assets_file).string());
	}
}


vector<ReelType>
Film::possible_reel_types() const
{
	/* Disallow SINGLE if we are referring to anything with >1 reel.  We have to include all
	 * the reel boundaries of things we refer to.
	 */
	for (auto c: content()) {
		if (auto dcp = dynamic_pointer_cast<DCPContent>(c)) {
			try {
				if (dcp->reference_anything() && dcp->reels(shared_from_this()).size() > 1) {
					return { ReelType::BY_VIDEO_CONTENT, ReelType::BY_LENGTH, ReelType::CUSTOM };
				}
			} catch (dcp::ReadError& e) {
				/* We couldn't read the DCP; it's probably missing */
			}
		}
	}

	return { ReelType::SINGLE, ReelType::BY_VIDEO_CONTENT, ReelType::BY_LENGTH, ReelType::CUSTOM };
}


vector<DCPAsset>
Film::reusable_dcp_assets() const
{
	if (_reuse_behaviour != ReuseBehaviour::COPY) {
		return {};
	}

	auto const film_reels = reels();
	vector<DCPAsset> reusable;

	auto overlapping_content = [this](dcpomatic::DCPTimePeriod period) {
		vector<shared_ptr<const Content>> overlaps;
		auto const film_content = content();
		std::copy_if(
			film_content.begin(),
			film_content.end(),
			std::back_inserter(overlaps),
			[this, period](shared_ptr<const Content> c) {
				return static_cast<bool>(c->period(shared_from_this()).overlap(period));
			});
		return overlaps;
	};

	auto video_is_reusable = [](shared_ptr<const DCPContent> dcp, vector<shared_ptr<const Content>> const& overlaps) {
		/* Check that none of the texts in any of the overlaps are burnt-in */
		return std::none_of(overlaps.begin(), overlaps.end(), [dcp](shared_ptr<const Content> c) {
			return c != dcp && std::any_of(c->text.begin(), c->text.end(), [](shared_ptr<const TextContent> tc) {
				return tc->use() && tc->burn();
			});
		});
	};

	auto audio_is_reusable = [this](shared_ptr<const DCPContent> dcp, vector<shared_ptr<const Content>> const& overlaps) {
		if (dcp->audio->mapping().input_channels() != audio_channels()) {
			return false;
		}
		if (!dcp->audio->mapping().mapped_one_to_one()) {
			return false;
		}
		return std::none_of(overlaps.begin(), overlaps.end(), [dcp](shared_ptr<const Content> c) {
			return c != dcp && c->audio && c->audio->mapping().mapped_output_channels().size() > 0;
		});
	};

	auto text_is_reusable = [](shared_ptr<const DCPContent> dcp, vector<shared_ptr<const Content>> const& overlaps) {
		return std::none_of(overlaps.begin(), overlaps.end(), [dcp](shared_ptr<const Content> c) {
			return c != dcp && std::any_of(c->text.begin(), c->text.end(), [](shared_ptr<const TextContent> tc) {
				return tc->use() && !tc->burn();
			});
		});
	};

	for (auto i: content()) {
		if (auto dcp = dynamic_pointer_cast<DCPContent>(i)) {
			if ((dcp->standard() == dcp::Standard::INTEROP) != interop()) {
				continue;
			}
			for (auto asset: dcp->assets(shared_from_this())) {
				if (std::find(film_reels.begin(), film_reels.end(), asset.period()) == film_reels.end()) {
					/* The asset's period does not match any reel in the DCP we will make */
					continue;
				}
				auto overlaps = overlapping_content(asset.period());
				switch (asset.type()) {
				case DCPAsset::Type::VIDEO:
					if (video_is_reusable(dcp, overlaps)) {
						reusable.push_back(asset);
					}
					break;
				case DCPAsset::Type::AUDIO:
					if (audio_is_reusable(dcp, overlaps)) {
						reusable.push_back(asset);
					}
					break;
				case DCPAsset::Type::TEXT:
					if (text_is_reusable(dcp, overlaps)) {
						reusable.push_back(asset);
					}
					break;
				}
			}
		}
	}

	return reusable;
}

