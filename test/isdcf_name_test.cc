/*
    Copyright (C) 2014-2021 Carl Hetherington <cth@carlh.net>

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


/** @file  test/isdcf_name_test.cc
 *  @brief Test creation of ISDCF names.
 *  @ingroup feature
 */


#include "lib/audio_content.h"
#include "lib/audio_mapping.h"
#include "lib/config.h"
#include "lib/content_factory.h"
#include "lib/dcp_content.h"
#include "lib/dcp_content_type.h"
#include "lib/ffmpeg_content.h"
#include "lib/film.h"
#include "lib/image_content.h"
#include "lib/ratio.h"
#include "lib/text_content.h"
#include "lib/video_content.h"
#include "test.h"
#include <boost/filesystem.hpp>
#include <boost/test/unit_test.hpp>


using std::make_shared;
using std::string;


BOOST_AUTO_TEST_CASE(isdcf_name_test)
{
	auto audio = content_factory("test/data/sine_440.wav")[0];
	auto film = new_test_film("isdcf_name_test", { audio });

	/* A basic test */

	film->set_name("My Nice Film");
	film->set_dcp_content_type(DCPContentType::from_isdcf_name("FTR"));
	film->set_container(Ratio::from_id("185"));
	film->set_isdcf_date(boost::gregorian::date(2014, boost::gregorian::Jul, 4));
	film->set_audio_language(dcp::LanguageTag("en-US"));
	film->set_content_versions({"1"});
	film->set_release_territory(dcp::LanguageTag::RegionSubtag("GB"));
	film->set_ratings({dcp::Rating("BBFC", "PG")});
	film->set_studio(string("ST"));
	film->set_facility(string("FAC"));
	film->set_interop(true);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "MyNiceFilm_FTR-1_F_EN-XX_GB-PG_10_2K_ST_20140704_FAC_IOP_OV");

	/* Check that specifying no audio language writes XX */
	film->set_audio_language(boost::none);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "MyNiceFilm_FTR-1_F_XX-XX_GB-PG_10_2K_ST_20140704_FAC_IOP_OV");

	/* Test a long name and some different data */

	film->set_name("My Nice Film With A Very Long Name");
	film->set_dcp_content_type(DCPContentType::from_isdcf_name("TLR"));
	film->set_container(Ratio::from_id("239"));
	film->set_isdcf_date(boost::gregorian::date(2014, boost::gregorian::Jul, 4));
	film->set_audio_channels(1);
	film->set_resolution(Resolution::FOUR_K);
	auto text = content_factory("test/data/subrip.srt")[0];
	BOOST_REQUIRE_EQUAL(text->text.size(), 1U);
	text->text[0]->set_burn(true);
	text->text[0]->set_language(dcp::LanguageTag("fr-FR"));
	film->examine_and_add_content({text});
	film->set_version_number(2);
	film->set_release_territory(dcp::LanguageTag::RegionSubtag("US"));
	film->set_ratings({dcp::Rating("MPA", "R")});
	film->set_studio(string("di"));
	film->set_facility(string("ppfacility"));
	BOOST_REQUIRE(!wait_for_jobs());
	audio = content_factory("test/data/sine_440.wav")[0];
	film->examine_and_add_content({audio});
	BOOST_REQUIRE(!wait_for_jobs());
	film->set_audio_language(dcp::LanguageTag("de-DE"));
	film->set_interop(false);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "MyNiceFilmWith_TLR-2_S_DE-fr_US-R_MOS_4K_DI_20140704_PPF_SMPTE_OV");

	/* Test the subs being marked as open captions */
	text->text[0]->set_type(TextType::OPEN_CAPTION);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "MyNiceFilmWith_TLR-2_S_DE-fr-OCAP_US-R_MOS_4K_DI_20140704_PPF_SMPTE_OV");
	text->text[0]->set_type(TextType::OPEN_SUBTITLE);

	/* Test to see that RU ratings like 6+ are stripped of their + */
	film->set_ratings({dcp::Rating("RARS", "6+")});
	BOOST_CHECK_EQUAL(film->dcp_name(false), "MyNiceFilmWith_TLR-2_S_DE-fr_US-6_MOS_4K_DI_20140704_PPF_SMPTE_OV");
	film->set_ratings({dcp::Rating("MPA", "R")});

	/* Test interior aspect ratio: shouldn't be shown with trailers */

	auto content = std::make_shared<ImageContent>("test/data/simple_testcard_640x480.png");
	film->examine_and_add_content({content});
	BOOST_REQUIRE(!wait_for_jobs());
	content->video->set_custom_ratio(1.33);
	film->set_container(Ratio::from_id("185"));
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "MyNiceFilmWith_TLR-2_F_DE-fr_US-R_MOS_4K_DI_20140704_PPF_SMPTE_OV");

	/* But should be shown for anything else */

	film->set_dcp_content_type(DCPContentType::from_isdcf_name("XSN"));
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "MyNiceFilmWith_XSN-2_F-133_DE-fr_US-R_MOS_4K_DI_20140704_PPF_SMPTE_OV");

	/* And it should always be numeric */

	content->video->set_custom_ratio(2.39);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "MyNiceFilmWith_XSN-2_F-239_DE-fr_US-R_MOS_4K_DI_20140704_PPF_SMPTE_OV");

	content->video->set_custom_ratio(1.9);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "MyNiceFilmWith_XSN-2_F-190_DE-fr_US-R_MOS_4K_DI_20140704_PPF_SMPTE_OV");

	/* And it should be possible to set any 'strange' ratio, not just the ones we know about */
	content->video->set_custom_ratio(2.2);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "MyNiceFilmWith_XSN-2_F-220_DE-fr_US-R_MOS_4K_DI_20140704_PPF_SMPTE_OV");
	content->video->set_custom_ratio(1.95);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "MyNiceFilmWith_XSN-2_F-195_DE-fr_US-R_MOS_4K_DI_20140704_PPF_SMPTE_OV");

	content->video->set_custom_ratio(1.33);

	/* Test 3D */

	film->set_three_d(true);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "MyNiceFilmWith_XSN-2-3D_F-133_DE-fr_US-R_MOS_4K_DI_20140704_PPF_SMPTE-3D_OV");

	/* Test content type modifiers */

	film->set_three_d(false);
	film->set_temp_version(true);
	film->set_pre_release(true);
	film->set_red_band(true);
	film->set_two_d_version_of_three_d(true);
	film->set_chain(string("MyChain"));
	film->set_luminance(dcp::Luminance(4.5, dcp::Luminance::Unit::FOOT_LAMBERT));
	film->set_video_frame_rate(48);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "MyNiceFilmWith_XSN-2-Temp-Pre-RedBand-MyChain-2D-45fl-48_F-133_DE-fr_US-R_MOS_4K_DI_20140704_PPF_SMPTE_OV");

	/* Test a name which is already in camelCase */

	film->set_three_d(false);
	film->set_temp_version(false);
	film->set_pre_release(false);
	film->set_red_band(false);
	film->set_two_d_version_of_three_d(false);
	film->set_chain(string(""));
	film->set_luminance(boost::none);
	film->set_video_frame_rate(24);
	film->set_name("IKnowCamels");
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "IKnowCamels_XSN-2_F-133_DE-fr_US-R_MOS_4K_DI_20140704_PPF_SMPTE_OV");

	/* And one in capitals */

	film->set_name("LIKE SHOUTING");
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "LikeShouting_XSN-2_F-133_DE-fr_US-R_MOS_4K_DI_20140704_PPF_SMPTE_OV");

	/* And one with underscores */

	film->set_name("LIKE_SHOUTING");
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "LikeShouting_XSN-2_F-133_DE-fr_US-R_MOS_4K_DI_20140704_PPF_SMPTE_OV");

	/* And one with hyphens */

	film->set_name("LIKE-SHOUTING");
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "LIKE-SHOUTING_XSN-2_F-133_DE-fr_US-R_MOS_4K_DI_20140704_PPF_SMPTE_OV");

	film->set_name("LIKE_SHOUTING");

	/* Test audio channel markup */

	film->set_audio_channels(6);
	auto sound = make_shared<FFmpegContent>("test/data/sine_440.wav");
	film->examine_and_add_content({sound});
	BOOST_REQUIRE(!wait_for_jobs());
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "LikeShouting_XSN-2_F-133_DE-fr_US-R_10_4K_DI_20140704_PPF_SMPTE_OV");

	AudioMapping mapping = sound->audio->mapping();

	mapping.set(0, dcp::Channel::LEFT, 1.0);
	sound->audio->set_mapping(mapping);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "LikeShouting_XSN-2_F-133_DE-fr_US-R_20_4K_DI_20140704_PPF_SMPTE_OV");
	mapping.set(0, dcp::Channel::RIGHT, 1.0);
	sound->audio->set_mapping(mapping);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "LikeShouting_XSN-2_F-133_DE-fr_US-R_30_4K_DI_20140704_PPF_SMPTE_OV");
	mapping.set(0, dcp::Channel::LFE, 1.0);
	sound->audio->set_mapping(mapping);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "LikeShouting_XSN-2_F-133_DE-fr_US-R_31_4K_DI_20140704_PPF_SMPTE_OV");
	mapping.set(0, dcp::Channel::LS, 1.0);
	sound->audio->set_mapping(mapping);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "LikeShouting_XSN-2_F-133_DE-fr_US-R_41_4K_DI_20140704_PPF_SMPTE_OV");
	mapping.set(0, dcp::Channel::RS, 1.0);
	sound->audio->set_mapping(mapping);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "LikeShouting_XSN-2_F-133_DE-fr_US-R_51_4K_DI_20140704_PPF_SMPTE_OV");
	mapping.set(0, dcp::Channel::HI, 1.0);
	sound->audio->set_mapping(mapping);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "LikeShouting_XSN-2_F-133_DE-fr_US-R_51_4K_DI_20140704_PPF_SMPTE_OV");

	film->set_audio_channels(8);
	mapping.set(0, dcp::Channel::HI, 1.0);
	sound->audio->set_mapping(mapping);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "LikeShouting_XSN-2_F-133_DE-fr_US-R_51-HI_4K_DI_20140704_PPF_SMPTE_OV");
	mapping.set(0, dcp::Channel::VI, 1.0);
	sound->audio->set_mapping(mapping);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "LikeShouting_XSN-2_F-133_DE-fr_US-R_51-HI-VI_4K_DI_20140704_PPF_SMPTE_OV");

	film->set_audio_channels(10);
	mapping.set(0, dcp::Channel::HI, 0.0);
	mapping.set(0, dcp::Channel::VI, 0.0);
	sound->audio->set_mapping(mapping);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "LikeShouting_XSN-2_F-133_DE-fr_US-R_51_4K_DI_20140704_PPF_SMPTE_OV");
	mapping.set(0, dcp::Channel::HI, 1.0);
	sound->audio->set_mapping(mapping);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "LikeShouting_XSN-2_F-133_DE-fr_US-R_51-HI_4K_DI_20140704_PPF_SMPTE_OV");
	mapping.set(0, dcp::Channel::VI, 1.0);
	sound->audio->set_mapping(mapping);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "LikeShouting_XSN-2_F-133_DE-fr_US-R_51-HI-VI_4K_DI_20140704_PPF_SMPTE_OV");

	film->set_audio_channels(12);
	mapping.set(0, dcp::Channel::BSL, 1.0);
	mapping.set(0, dcp::Channel::BSR, 1.0);
	mapping.set(0, dcp::Channel::HI, 0.0);
	mapping.set(0, dcp::Channel::VI, 0.0);
	sound->audio->set_mapping(mapping);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "LikeShouting_XSN-2_F-133_DE-fr_US-R_71_4K_DI_20140704_PPF_SMPTE_OV");
	mapping.set(0, dcp::Channel::HI, 1.0);
	sound->audio->set_mapping(mapping);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "LikeShouting_XSN-2_F-133_DE-fr_US-R_71-HI_4K_DI_20140704_PPF_SMPTE_OV");
	mapping.set(0, dcp::Channel::VI, 1.0);
	sound->audio->set_mapping(mapping);
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "LikeShouting_XSN-2_F-133_DE-fr_US-R_71-HI-VI_4K_DI_20140704_PPF_SMPTE_OV");

	/* Check that the proper codes are used, not just part of the language code; in this case, QBP instead of PT(#2235) */
	film->set_audio_language(dcp::LanguageTag("pt-BR"));
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "LikeShouting_XSN-2_F-133_QBP-fr_US-R_71-HI-VI_4K_DI_20140704_PPF_SMPTE_OV");

	/* Check that nothing is added for non-existent ratings */
	film->set_ratings({});
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "LikeShouting_XSN-2_F-133_QBP-fr_US_71-HI-VI_4K_DI_20140704_PPF_SMPTE_OV");
}


BOOST_AUTO_TEST_CASE(isdcf_name_with_atmos)
{
	/* See the comment in isdcf_name_with_ccap below: no subtitles here either,
	 * so Territory's live fallback picks INT-TL.  A *directory-scoped*
	 * ConfigRestorer (not the bare no-argument one) is required here: this
	 * test's new_test_film() -> use_template() reads/creates Config's cached
	 * "default.xml" template via a FRESH State::read_path()/write_path() call
	 * every time, so if an earlier test in this binary used ANY ConfigRestorer
	 * (even a bare one -- its destructor resets State::override_path to
	 * boost::none, not back to the test sandbox), that lookup would silently
	 * fall through to the real machine's ~/.config/dcpomatic2, picking up
	 * whatever unrelated Studio/Facility state happens to be cached there. */
	ConfigRestorer cr(boost::filesystem::current_path() / "build/test/isdcf_name_with_atmos_config");

	auto content = content_factory(TestPaths::private_data() / "atmos_asset.mxf");
	auto film = new_test_film("isdcf_name_with_atmos", content);
	film->set_isdcf_date(boost::gregorian::date(2023, boost::gregorian::Jan, 18));
	film->set_name("Hello");

	BOOST_CHECK_EQUAL(film->isdcf_name(false), "Hello_TST-1_F_XX-XX_INT-TL_MOS-IAB_2K_NULL_20230118_NUL_SMPTE_OV");
}


BOOST_AUTO_TEST_CASE(isdcf_name_with_ccap)
{
	/* Neither Studio, Facility nor Territory is set on this film, so the ISDCF
	 * name gets the ISDCF-documented "no registered value" sentinels for the
	 * first two (NULL / NUL) and, for Territory, the TD/TL fallback computed
	 * live from the film's own subtitle state (here: a closed caption is
	 * present, so INT-TD) -- see the comment in Film::isdcf_name().  See the
	 * comment in isdcf_name_with_atmos above for why this needs a
	 * directory-scoped ConfigRestorer rather than the bare one. */
	ConfigRestorer cr(boost::filesystem::current_path() / "build/test/isdcf_name_with_ccap_config");

	auto content = content_factory("test/data/short.srt")[0];
	auto film = new_test_film("isdcf_name_with_ccap", { content });
	content->text[0]->set_use(true);
	content->text[0]->set_type(TextType::CLOSED_CAPTION);
	content->text[0]->set_dcp_track(DCPTextTrack("Foo", dcp::LanguageTag("de-DE")));
	film->set_isdcf_date(boost::gregorian::date(2023, boost::gregorian::Jan, 18));
	film->set_name("Hello");

	BOOST_CHECK_EQUAL(film->isdcf_name(false), "Hello_TST-1_F_XX-DE-CCAP_INT-TD_MOS_2K_NULL_20230118_NUL_SMPTE_OV");
}


BOOST_AUTO_TEST_CASE(isdcf_name_with_closed_subtitles)
{
	/* See the comments in isdcf_name_with_atmos/isdcf_name_with_ccap above. */
	ConfigRestorer cr(boost::filesystem::current_path() / "build/test/isdcf_name_with_closed_subtitles_config");

	auto content = content_factory("test/data/short.srt")[0];
	auto film = new_test_film("isdcf_name_with_closed_subtitles", { content });
	content->text[0]->set_use(true);
	content->text[0]->set_type(TextType::CLOSED_SUBTITLE);
	content->text[0]->set_dcp_track(DCPTextTrack("Foo", dcp::LanguageTag("de-DE")));
	film->set_isdcf_date(boost::gregorian::date(2023, boost::gregorian::Jan, 18));
	film->set_name("Hello");

	BOOST_CHECK_EQUAL(film->isdcf_name(false), "Hello_TST-1_F_XX-DE_INT-TD_MOS_2K_NULL_20230118_NUL_SMPTE_OV");
}


BOOST_AUTO_TEST_CASE(isdcf_name_with_accent)
{
	/* No subtitle content at all here, so Territory's live fallback picks
	 * INT-TL rather than isdcf_name_with_ccap/closed_subtitles' INT-TD; see
	 * the comment there, and see isdcf_name_with_atmos above for why this
	 * needs a directory-scoped ConfigRestorer. */
	ConfigRestorer cr(boost::filesystem::current_path() / "build/test/isdcf_name_with_accent_config");

	auto film = new_test_film("isdcf_name_test_with_accent");
	film->set_isdcf_date(boost::gregorian::date(2023, boost::gregorian::Jan, 18));
	film->set_name("BezüglichMeineKatze");
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "BezuglichMeine_TST-1_F_XX-XX_INT-TL_MOS_2K_NULL_20230118_NUL_SMPTE_OV");
}


BOOST_AUTO_TEST_CASE(isdcf_name_with_non_standard_multiple_languages)
{
	/* Same directory-scoped ConfigRestorer as the tests above: this film sets
	 * no Studio/Facility/Territory, so the name it produces depends on the
	 * machine's own Config defaults unless they are sandboxed here.  It also
	 * drops the Config object again when the test ends, which scopes the
	 * option set on the next line (upstream sets it in this test now). */
	ConfigRestorer cr(boost::filesystem::current_path() / "build/test/isdcf_name_with_non_standard_multiple_languages_config");
	Config::instance()->set_add_multiple_open_text_languages_to_isdcf_name(true);

	auto content1 = content_factory("test/data/short.srt")[0];
	auto content2 = content_factory("test/data/short.srt")[0];
	auto film = new_test_film("isdcf_name_with_non_standard_multiple_languages", { content1, content2 });
	content1->text[0]->set_use(true);
	content1->text[0]->set_type(TextType::OPEN_SUBTITLE);
	content1->text[0]->set_language(dcp::LanguageTag("fr-FR"));
	content2->text[0]->set_use(true);
	content2->text[0]->set_type(TextType::OPEN_SUBTITLE);
	content2->text[0]->set_language(dcp::LanguageTag("de-DE"));
	content2->text[0]->set_language_is_additional(true);
	film->set_isdcf_date(boost::gregorian::date(2023, boost::gregorian::Jan, 18));
	film->set_name("Hello World");
	/* Both OPEN languages are named (upstream now takes that from the
	 * AddMultipleOpenTextLanguagesToISDCFName option, set above); then this
	 * fork's Territory fallback picks INT-TD because subtitles are present,
	 * and the fork's NULL/NUL Studio/Facility sentinels apply. */
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "HelloWorld_TST-1_F_XX-FR-DE_INT-TD_MOS_2K_NULL_20230118_NUL_SMPTE_OV");
}


/** A completely bare film (no Territory, Studio or Facility set, and no
 *  subtitle content) must still get a full, standard-correct 12-part ISDCF
 *  name: Territory falls back to INT-TL (no subtitle language), and Studio
 *  /Facility get the ISDCF-documented "no registered code" sentinels NULL
 *  and NUL (registry-page.isdcf.com), rather than the pre-fix 9-part name
 *  that silently omitted all three. */
BOOST_AUTO_TEST_CASE(isdcf_name_full_twelve_parts_no_subtitles)
{
	/* See isdcf_name_with_atmos above for why this needs a directory-scoped
	 * ConfigRestorer rather than the bare one. */
	ConfigRestorer cr(boost::filesystem::current_path() / "build/test/isdcf_name_full_twelve_parts_no_subtitles_config");

	auto film = new_test_film("isdcf_name_full_twelve_parts_no_subtitles");
	film->set_isdcf_date(boost::gregorian::date(2023, boost::gregorian::Jan, 18));
	film->set_name("Hello");

	BOOST_CHECK_EQUAL(film->isdcf_name(false), "Hello_TST-1_F_XX-XX_INT-TL_MOS_2K_NULL_20230118_NUL_SMPTE_OV");
}


/** As isdcf_name_full_twelve_parts_no_subtitles, but with a subtitle language
 *  present: Territory's live fallback must pick INT-TD instead. */
BOOST_AUTO_TEST_CASE(isdcf_name_full_twelve_parts_with_subtitles)
{
	/* See isdcf_name_with_atmos above for why this needs a directory-scoped
	 * ConfigRestorer rather than the bare one. */
	ConfigRestorer cr(boost::filesystem::current_path() / "build/test/isdcf_name_full_twelve_parts_with_subtitles_config");

	auto content = content_factory("test/data/short.srt")[0];
	auto film = new_test_film("isdcf_name_full_twelve_parts_with_subtitles", { content });
	content->text[0]->set_use(true);
	content->text[0]->set_type(TextType::CLOSED_SUBTITLE);
	content->text[0]->set_dcp_track(DCPTextTrack("Foo", dcp::LanguageTag("de-DE")));
	film->set_isdcf_date(boost::gregorian::date(2023, boost::gregorian::Jan, 18));
	film->set_name("Hello");

	BOOST_CHECK_EQUAL(film->isdcf_name(false), "Hello_TST-1_F_XX-DE_INT-TD_MOS_2K_NULL_20230118_NUL_SMPTE_OV");
}



/** A registered TWO-character Facility code must appear in the name.
 *
 *  The DCNC Facility field is two OR three characters ([A-Z0-9]{2,3} -- the
 *  same rule Clairmeta's check_dcnc_compliance applies), but isdcf_name() used
 *  to require three and DROPPED anything shorter.  That does not leave a gap:
 *  it shortens the name to 11 fields, so a QC tool splitting on "_" reads
 *  Standard where it expects Facility and Package Type where it expects
 *  Standard.  Studio's own minimum (2, for a {2,4} field) was always right,
 *  and is checked here beside it so a future "tidy-up" cannot align the two on
 *  the wrong number.
 */
BOOST_AUTO_TEST_CASE(isdcf_name_two_character_facility)
{
	/* See isdcf_name_with_atmos above for why this needs a directory-scoped
	 * ConfigRestorer rather than the bare one. */
	ConfigRestorer cr(boost::filesystem::current_path() / "build/test/isdcf_name_two_character_facility_config");

	auto film = new_test_film("isdcf_name_two_character_facility");
	film->set_isdcf_date(boost::gregorian::date(2023, boost::gregorian::Jan, 18));
	film->set_name("Hello");
	film->set_studio(string("AB"));
	film->set_facility(string("QQ"));

	BOOST_CHECK_EQUAL(film->isdcf_name(false), "Hello_TST-1_F_XX-XX_INT-TL_MOS_2K_AB_20230118_QQ_SMPTE_OV");

	/* One character is NOT a code in either field, and must still be dropped
	 * rather than written out as a one-character field. */
	film->set_studio(string("A"));
	film->set_facility(string("Q"));
	BOOST_CHECK_EQUAL(film->isdcf_name(false), "Hello_TST-1_F_XX-XX_INT-TL_MOS_2K_20230118_SMPTE_OV");
}


BOOST_AUTO_TEST_CASE(isdcf_name_with_pillarboxed_ov)
{
	auto flat = content_factory("test/data/flat_red.png")[0];
	auto ov = new_test_film("isdcf_name_with_pillarboxed_ov_ov", { flat });
	flat->video->set_crop(Crop(39, 39, 0, 0));
	make_and_verify_dcp(ov);

	auto ov_dcp = make_shared<DCPContent>(ov->dir(ov->dcp_name()));
	auto vf = new_test_film("isdcf_name_with_pillarboxed_ov_vf", { ov_dcp });
	vf->set_isdcf_date(boost::gregorian::date(2023, boost::gregorian::Jan, 18));
	vf->set_name("Hello World");
	ov_dcp->set_reference_video(true);
	vf->write_metadata();

	/* The fork's name carries the Territory TD/TL fallback and the NULL/NUL
	 * Studio/Facility sentinels on every film (see
	 * isdcf_name_full_twelve_parts_no_subtitles above), so this is upstream's
	 * pillarboxed-OV name re-based onto the fork's 12-part form. */
	BOOST_CHECK_EQUAL(vf->isdcf_name(false), "HelloWorld_TST-1_F-178_XX-XX_INT-TL_51_2K_NULL_20230118_NUL_SMPTE_VF");
}


BOOST_AUTO_TEST_CASE(isdcf_name_with_accented_capital)
{
	/* See isdcf_name_with_atmos above for why this needs a directory-scoped
	 * ConfigRestorer rather than the bare one. */
	ConfigRestorer cr(boost::filesystem::current_path() / "build/test/isdcf_name_with_accented_capital_config");

	auto film = new_test_film("isdcf_name_with_accented_capital");
	film->set_isdcf_date(boost::gregorian::date(2023, boost::gregorian::Jan, 18));
	film->set_name("Cinq étapes");

	BOOST_CHECK_EQUAL(film->isdcf_name(false), "CinqEtapes_TST-1_F_XX-XX_INT-TL_MOS_2K_NULL_20230118_NUL_SMPTE_OV");
}
