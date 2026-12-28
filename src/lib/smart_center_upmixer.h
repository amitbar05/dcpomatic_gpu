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


/** @file  src/lib/smart_center_upmixer.h
 *  @brief SmartCenterUpmixer class.
 */


#include "audio_processor.h"


/** @class SmartCenterUpmixer
 *  @brief Mono -> C; stereo -> L/C/R at a spread ANGLE, power-conserving at
 *  every setting.
 *
 *  Cinema dialogue belongs in the CENTRE speaker, but mono/stereo sources have
 *  no discrete centre.  A MONO source is simply played from the centre
 *  speaker: C = M, L and R silent, at EVERY setting of the mix angle (why it
 *  is not spread: see below).
 *
 *  A STEREO source gets a centre derived at an angle theta (degrees, from
 *  Config::Slang::mix_angle_deg; the simplified UI's Sound card offers
 *  0 = Off, 30 = Soft, 45 = Hard):
 *
 *    stereo, m = (L+R)/2:   L' = L - (1 - cos t) * m
 *                           R' = R - (1 - cos t) * m
 *                           C  = sqrt(2) * sin t * m
 *
 *  cos^2(t) of the shared energy stays in the speakers it came from and
 *  sin^2(t) moves, so L'^2 + R'^2 + C^2 = L^2 + R^2 exactly, per sample, at
 *  EVERY angle: the angle places the sound, it is not a level control.  At 30
 *  deg the stereo C is (L+R)/(2*sqrt(2)) -- the fixed matrix this class
 *  shipped before 2026-11-02.
 *
 *  The stereo endpoints:
 *
 *  * t = 0 is OFF, exactly: the gains are (0, 0) in IEEE arithmetic so L and R
 *    keep their bits with C silent.
 *  * t = 45 moves half of the pair's mid power to C (C = m exactly).
 *  * t = 90 (not offered in the simple UI) is the all-moved end: sides carry
 *    only the difference signal, C = sqrt(2)*m -- reachable by hand-editing
 *    the config; it can push C past full scale on correlated full-scale input.
 *
 *  What the angle deliberately gave up for stereo (owner's instruction,
 *  2026-11-02): the previous matrix was chosen for properties the angle family
 *  cannot hold at its middle settings.  Stereo used to be a FULL extraction
 *  (C = m, L' = L - m), which preserves the image exactly (L' + C == L) and
 *  never doubles dialogue into a phantom; partial extraction leaves part of
 *  the mid in the sides, so at 30/45 centred content plays from C AND a
 *  phantom.  The UI's Off/Soft/Hard names say the same thing in user
 *  language: 0 mixes nothing, 30 keeps most of the image where it was, 45
 *  moves half of it.
 *
 *  MONO IS NOT SPREAD (owner's decision, 2026-12-28, after a listening test).
 *  From 2026-11-02 the mono source followed the same angle -- C = cos t * M,
 *  L = R = sin t / sqrt(2) * M, power-conserving like the stereo -- to sit
 *  level with the stereo leg.  That conserves power in the FILE, per sample,
 *  which is the wrong place to conserve it: in a room the left and right
 *  speakers are farther from the seats than the centre one, so their copies
 *  of the SAME waveform arrive a few milliseconds late and add to the
 *  centre's at a frequency-dependent phase -- a comb filter at every seat.
 *  At the 30-degree default the sides summed to 0.816 of the centre, and the
 *  2026-11-10 test DCP's gains work out at a centre seat to -14.7 dB ..
 *  +5.2 dB against centre-alone across the speech band; its dialogue was
 *  heard as muffled and weak.  Dolby's 5.1-Channel Production Guidelines
 *  (5.3.1) describe the same effect.  Centre-only is cinema practice for a
 *  mono print, and it is the t = 0 behaviour the class always had.  For a
 *  mono-only film the peak-based auto-gain now lands lower than the spread's
 *  did (by 1.25 dB at Soft, 3 dB at Hard): the centre carries the source at
 *  unity and nothing else carries anything.
 *
 *  LFE/Ls/Rs stay silent: cinema surrounds are calibrated lower and are an
 *  array with their own delay, and LFE is a dedicated effects channel, so
 *  neither is derived from front content (ISDCF Doc4 Note 1: not all channels
 *  need to be present).
 *
 *  MONO sources take a third input leg (MONO_INPUT) rather than being fed to
 *  both L/R legs: a mono signal on both stereo legs has no difference, so it
 *  runs the stereo matrix -- the sides keep cos(t) of it and only part of
 *  it reaches C (none at all at t = 0) -- and no linear matrix on (L, R) can
 *  turn that into centre-only.  The extra leg carries the missing
 *  information, keeps the processor linear and time-invariant, and leaves the
 *  stereo path bit-identical.
 *
 *  The stereo family mirrors encoder/src/dcp/audio_mix.py (the GPU export's
 *  Python reference) and dcp_audio/dcp_audio/mix.py (the standalone package's
 *  reference implementation).  The mono half does not, as of 2026-12-28: both
 *  mirrors, and the standalone gate that compiles the matrix block
 *  (tests/test_smart_center_matrix.py), still carry the angle-parameterised
 *  mono family and need the same change.
 */
class SmartCenterUpmixer : public AudioProcessor
{
public:
	std::string name() const override;
	std::string id() const override;
	int out_channels() const override;
	std::shared_ptr<AudioProcessor> clone(int) const override;
	void make_audio_mapping_default(AudioMapping& mapping) const override;
	std::vector<NamedChannel> input_names() const override;

	/** Input leg a mono source is routed to (the L/R legs stay for stereo). */
	static constexpr int MONO_INPUT = 2;

	/** The default spread angle in degrees: 30, the "Soft" simple-UI choice.
	 *  No gain above 1 at that setting, so an in-range input cannot leave
	 *  range (at 45 the stereo gains are 0.854/0.854/1.0 -- C can touch but
	 *  not pass full scale; see the class comment for 90).  Mono is (1, 0)
	 *  at every angle. */
	static constexpr int DEFAULT_ANGLE_DEG = 30;

protected:
	std::shared_ptr<AudioBuffers> do_run(std::shared_ptr<const AudioBuffers>, int channels) override;
};
