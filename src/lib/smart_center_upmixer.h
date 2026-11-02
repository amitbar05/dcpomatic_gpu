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
 *  @brief Mono/stereo -> L/C/R at a spread ANGLE, power-conserving at every
 *  setting.
 *
 *  Cinema dialogue belongs in the CENTRE speaker, but mono/stereo sources have
 *  no discrete centre.  This processor derives one at an angle theta (degrees,
 *  from Config::Slang::mix_angle_deg; the simplified UI's Sound card offers
 *  0 = Off, 30 = Soft, 45 = Hard):
 *
 *    stereo, m = (L+R)/2:   L' = L - (1 - cos t) * m
 *                           R' = R - (1 - cos t) * m
 *                           C  = sqrt(2) * sin t * m
 *    mono (its own leg):    C  = cos t * M
 *                           L  = R = sin t / sqrt(2) * M
 *
 *  cos^2(t) of the energy stays in the speakers it came from and sin^2(t)
 *  moves, so BOTH matrices satisfy L'^2 + R'^2 + C^2 = L^2 + R^2 (+ M^2)
 *  exactly, per sample, at EVERY angle: the angle places the sound, it is not
 *  a level control.  At 30 deg the stereo C is (L+R)/(2*sqrt(2)) -- the fixed
 *  matrix this class shipped before 2026-11-02 -- and the mono side gain is
 *  the same constant, so the two legs sit level-matched.
 *
 *  The endpoints:
 *
 *  * t = 0 is OFF, exactly: the stereo gains are (0, 0) in IEEE arithmetic so
 *    L and R keep their bits with C silent, and mono plays from the centre
 *    speaker ALONE (cinema practice for a mono print; see below).
 *  * t = 45 moves half the pair's mid power to C (C = m exactly) and spreads
 *    mono evenly-ish over the three fronts (0.707/0.5/0.5).
 *  * t = 90 (not offered in the simple UI) is the all-moved end: sides carry
 *    only the difference signal, C = sqrt(2)*m -- reachable by hand-editing
 *    the config; it can push C past full scale on correlated full-scale input.
 *
 *  What this deliberately gave up (owner's instruction, 2026-11-02): the
 *  previous matrices were chosen for properties the angle family cannot hold
 *  at its middle settings.  Stereo used to be a FULL extraction (C = m,
 *  L' = L - m), which preserves the image exactly (L' + C == L) and never
 *  doubles dialogue into a phantom; partial extraction leaves part of the mid
 *  in the sides, so at 30/45 centred content plays from C AND a quieter
 *  phantom.  Mono used to be C = M with the sides at -3 dB on top, which read
 *  +3.01 dB Leq(m) against the same content as stereo (pinned by the
 *  encoder's test_loudness until this change); the power-preserving spread
 *  removes that gap.  The UI's Off/Soft/Hard names say the same thing in
 *  user language: 0 mixes nothing, 30 keeps most of the image where it was,
 *  45 moves half of it.
 *
 *  LFE/Ls/Rs stay silent: cinema surrounds are calibrated lower and are an
 *  array with their own delay, and LFE is a dedicated effects channel, so
 *  neither is derived from front content (ISDCF Doc4 Note 1: not all channels
 *  need to be present).
 *
 *  MONO sources take a third input leg (MONO_INPUT) rather than being fed to
 *  both L/R legs: with a mono signal on both stereo legs the sides carry the
 *  difference (zero) and no linear matrix on (L, R) can spread it.  The extra
 *  leg carries the missing information, keeps the processor linear and
 *  time-invariant, and leaves the stereo path bit-identical.
 *
 *  Mirrors encoder/src/dcp/audio_mix.py (the GPU export's Python reference)
 *  and dcp_audio/dcp_audio/mix.py (the standalone package's reference
 *  implementation, where the two families are tested against the same
 *  power-preservation identity).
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
	 *  Every gain below 1 at that setting, so an in-range input cannot leave
	 *  range (at 45 the gains are 0.854/0.854/1.0 -- C can touch but not
	 *  pass full scale; see the class comment for 90). */
	static constexpr int DEFAULT_ANGLE_DEG = 30;

protected:
	std::shared_ptr<AudioBuffers> do_run(std::shared_ptr<const AudioBuffers>, int channels) override;
};
