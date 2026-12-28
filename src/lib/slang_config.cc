/*
    Copyright (C) 2026 Amit Bar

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

#include "slang_config.h"
#include "config.h"
#include <cstdlib>
#include <cstring>


bool
slang_path_enabled()
{
	/* The env switch overrides the config in BOTH directions: =0 forces the
	 * OpenJPEG path (the test suite runs with it, so no test can reach for a
	 * frame server that is not there), any other value forces the GPU path.
	 * Unset, the Preferences -> GPU (Slang) box decides -- and it is ticked
	 * on a fresh config, since 2026-12-28. */
	auto const env = getenv("DCPOMATIC_SLANG");
	if (env && strcmp(env, "0") == 0) {
		return false;
	}
	return env != nullptr || Config::instance()->slang().enable;
}

#endif
