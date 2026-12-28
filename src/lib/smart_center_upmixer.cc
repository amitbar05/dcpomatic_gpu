/*
    Copyright (C) 2026 the DCP-o-matic Slang GPU integration

    This file is part of DCP-o-matic.

    DCP-o-matic is free software; you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 2 of the License, or
    (at your option) any later version.

    DCP-o-matic is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with DCP-o-matic.  If not, see <http://www.gnu.org/licenses/>.

*/


#include "audio_buffers.h"
#include "audio_mapping.h"
#include "config.h"
#include "smart_center_upmixer.h"
#include <cmath>

#include "i18n.h"


using std::make_shared;
using std::min;
using std::shared_ptr;
using std::string;
using std::vector;


/* SLANG_SMART_CENTER_MATRIX_BEGIN (dependency-free and inside these markers:
 * tests/test_smart_center_matrix.py slices this block out and compiles it
 * standalone, so the matrix is EXECUTED by the gate rather than eyeballed). */

/** The four gains of the smart-centre upmix.
 *
 *  `angle_deg` places the stereo mid between "nothing moves" (0) and
 *  "everything moves" (90); the callers compute these ONCE PER STREAM, never
 *  per sample.  cos^2 of the shared energy stays where it came from and sin^2
 *  moves, so the stereo matrix below conserves power exactly at every angle:
 *
 *      stereo, m = (L+R)/2:   L' = L - side * m,  C = centre * m
 *
 *  At angle 0 the stereo pair comes out EXACTLY (0, 0) (1 - cos 0 == 0 in
 *  IEEE arithmetic), so stereo keeps its bits with a silent centre.  Angles
 *  are clamped to [0, 90]: past 90 the sides stop giving energy up and start
 *  being amplified, which no caller means.
 *
 *  The mono pair is NOT a function of the angle: (1, 0) at every setting, so
 *  a mono source plays from the centre speaker alone (C = M, L and R silent)
 *  whatever the Sound card's Centre mix is set to.  From 2026-11-02 until
 *  2026-12-28 it shared the stereo's angle (C = cos a * M, L = R =
 *  sin a / sqrt 2 * M).  That conserves power per sample in the FILE, and
 *  comb-filters in a room: the left and right speakers sit farther from the
 *  seats than the centre one, so their copies of the SAME waveform arrive a
 *  few milliseconds late and add to the centre's at a frequency-dependent
 *  phase.  At the 30-degree default the sides summed to 0.816 of the centre
 *  -- within 5 degrees of the angle (35.3) at which they equal it and cancel
 *  it entirely at the notches -- so the 2026-11-10 test DCP's gains work out,
 *  at a centre seat, to -14.7 dB .. +5.2 dB against centre-alone across the
 *  speech band.  The owner heard its dialogue as muffled and weak and decided
 *  that mono is centre-only (Dolby's 5.1-Channel Production Guidelines,
 *  5.3.1, describe the same effect).  The two parameters stay so this block's
 *  signature is unchanged for do_run(), the Python mirrors and the standalone
 *  gate that compiles it.
 */
static void
smart_center_gains(int angle_deg, float* side, float* centre,
		   float* mono_centre, float* mono_side)
{
	float const clamped = std::min(90.0f, std::max(0.0f, static_cast<float>(angle_deg)));
	float const a = clamped * static_cast<float>(M_PI) / 180.0f;
	*side = 1.0f - std::cos(a);
	*centre = std::sqrt(2.0f) * std::sin(a);
	*mono_centre = 1.0f;
	*mono_side = 0.0f;
}


/** One sample through the upmix matrix.
 *
 *  `left`/`right` are the stereo legs, `mono` the mono leg (zero unless a mono
 *  source is routed there); the gains come from smart_center_gains().  The
 *  three outputs are the front DCP channels.  The two legs' terms add
 *  linearly, so a film holding one mono AND one stereo content simply runs
 *  both: the stereo matrix on the L/R legs and C = M for the mono leg.
 */
static void
smart_center_sample(float left, float right, float mono,
		    float side, float centre, float mono_centre, float mono_side,
		    float* l, float* r, float* c)
{
	float const mid = 0.5f * (left + right);
	*l = left - side * mid + mono_side * mono;
	*r = right - side * mid + mono_side * mono;
	*c = centre * mid + mono_centre * mono;
}

/* SLANG_SMART_CENTER_MATRIX_END */


string
SmartCenterUpmixer::name() const
{
	/* NOT "dialogue extraction", which this was called until 2026-07-25: nothing
	 * here separates dialogue from anything else.  It is a fixed matrix on the
	 * front channels, and what lands in the centre is whatever L and R have in
	 * common -- usually the dialogue, but a centred music stem or a mono effect
	 * just as much.  Naming it after a source-separation it does not perform
	 * promised the user an algorithm, and left them reading the maths below to
	 * find out what actually happens.  Say what goes in and what comes out. */
	return _("Smart centre (mono/stereo to L, C, R)");
}


string
SmartCenterUpmixer::id() const
{
	return N_("smart-center-upmixer");
}


int
SmartCenterUpmixer::out_channels() const
{
	/* SIX, not the three this matrix actually writes -- matching upstream's
	 * UpmixerA/UpmixerB, which also fill only some of the six they declare.
	 *
	 * This number is not just a buffer size.  Film::mapped_audio_channels()
	 * treats a processor's declared outputs as the film's mapped channels, and
	 * audio_channel_types() turns those into the DCNC AudioType field of the
	 * DCP's name.  Declaring 3 gave {L, R, C}: three non-LFE channels and no
	 * LFE, formatted as "30" -- which is not one of the codes the convention
	 * defines (10, 20, 51, 71, MOS).  Every mono/stereo GPU
	 * export was therefore named ..._30_..., while the sound MXF beside it
	 * declared MainSoundConfiguration "51/L,R,C,-,-,-"; QC tools reject the
	 * field outright ("not matching any naming convention field"), and this
	 * repo's own src/dcp/isdcf.py would refuse to generate it.  Six describes
	 * the essence that is actually wrapped, silent surrounds included -- which
	 * is exactly what ISDCF Doc 4 Note 1 allows.
	 *
	 * Sample-identical: AudioProcessor::run() passes min(channels,
	 * out_channels()) to do_run(), which re-clamps with min(channels, 3) before
	 * writing anything, and run() then widens a narrow result to the film's
	 * channel count with silence anyway.  The only thing that moves is the
	 * name.
	 */
	return 6;
}


shared_ptr<AudioProcessor>
SmartCenterUpmixer::clone(int) const
{
	return make_shared<SmartCenterUpmixer>();
}


shared_ptr<AudioBuffers>
SmartCenterUpmixer::do_run(shared_ptr<const AudioBuffers> in, int channels)
{
	int const N = min(channels, 3);
	auto out = make_shared<AudioBuffers>(channels, in->frames());
	out->make_silent();
	/* The mix angle is a CONFIG preference (the simple UI's Sound card), not a
	 * film property, so it is read here.  A config the UI never wrote holds
	 * the default (30, "Soft"); values the UI does not offer are clamped by
	 * smart_center_gains().  Gains once per call: per-stream, not per-sample.
	 * The angle governs the stereo legs only; the mono leg is centre-only at
	 * every angle (see smart_center_gains()). */
	auto const angle = Config::instance()->slang().mix_angle_deg;
	float side = 0.0f;
	float centre = 0.0f;
	float mono_centre = 0.0f;
	float mono_side = 0.0f;
	smart_center_gains(angle, &side, &centre, &mono_centre, &mono_side);
	/* A film pinned to fewer channels than the mono leg's index has no leg to
	 * read; the mono term then falls out and the stereo maths is untouched.
	 * Film::set_audio_channels() and the read path now RAISE the film to the
	 * processor's channel floor (Film::minimum_audio_channels, 2026-11-04:
	 * "Do not allow the centre-only mono signal to disappear without
	 * warning"), so this should not be reachable from a saved film any more;
	 * the guard stays as defence in depth rather than an assumption that
	 * every future caller clamps. */
	auto const have_mono = in->channels() > MONO_INPUT;
	/* L/R are read unconditionally below; a film pinned to 1 channel has no
	 * data()[1], and data() is a vector of exactly channels() pointers. */
	auto const have_left = in->channels() > 0;
	auto const have_right = in->channels() > 1;
	for (int i = 0; i < in->frames(); ++i) {
		auto const left = have_left ? in->data()[0][i] : 0.0f;
		auto const right = have_right ? in->data()[1][i] : 0.0f;
		auto const mono = have_mono ? in->data()[MONO_INPUT][i] : 0.0f;
		if (N >= 3) {
			/* Angle-parameterised extraction / spread -- see
			 * smart_center_gains() above. */
			smart_center_sample(
				left, right, mono,
				side, centre, mono_centre, mono_side,
				&out->data()[0][i], &out->data()[1][i], &out->data()[2][i]
				);
		} else {
			/* No centre slot (film pinned < 3 channels): pass L/R
			 * through so dialogue survives as a phantom centre rather
			 * than vanishing into an unwritten mid.
			 *
			 * `mono` is necessarily zero here and is deliberately not
			 * added.  The buffer this reads has the FILM's channel
			 * count (Player::remap fills it that way), so a film narrow
			 * enough to take this branch has fewer channels than the
			 * mono leg's own index -- have_mono above is false, and no
			 * mono content is present in the buffer to pass through at
			 * any gain.  Routing mono into a film pinned below three
			 * channels loses it; the answer to that is the channel floor
			 * (Film::minimum_audio_channels, enforced by set_audio_channels
			 * and the read path since 2026-11-04), not arithmetic on a
			 * value that cannot be non-zero. */
			if (N > 0) {
				out->data()[0][i] = left;
			}
			if (N > 1) {
				out->data()[1][i] = right;
			}
		}
	}

	return out;
}


void
SmartCenterUpmixer::make_audio_mapping_default(AudioMapping& mapping) const
{
	AudioProcessor::make_audio_mapping_default(mapping);

	auto const inputs = mapping.input_channels();

	if (inputs == 1) {
		/* Mono: its own leg, which do_run() plays from the centre speaker
		 * alone at every mix angle.  (Feeding both L/R legs instead --
		 * what this did until 2026-07-25 -- runs the STEREO matrix on
		 * it: an identical signal on both legs leaves cos(a) of it on
		 * the sides and puts only part of it in C, and at angle 0
		 * nothing in C at all.) */
		mapping.set(0, MONO_INPUT, 1);
		return;
	}

	/* Stereo (or more): first two channels are our L/R. */
	for (int i = 0; i < min(2, inputs); ++i) {
		mapping.set(i, i, 1);
	}
}


vector<NamedChannel>
SmartCenterUpmixer::input_names() const
{
	vector<NamedChannel> names = {
		NamedChannel(_("Left"), 0),
		NamedChannel(_("Right"), 1),
		/* Not a DCP channel: the leg a mono source takes to the centre
		 * speaker.  Named for what routing content here DOES, since that
		 * is what the mapping grid is asking the operator. */
		NamedChannel(_("Mono (to centre)"), SmartCenterUpmixer::MONO_INPUT)
	};

	for (auto name: AudioProcessor::input_names()) {
		names.push_back(name);
	}

	return names;
}
