// Single include of every kernel source: device header (or its CPU emulation), shared
// device helpers and the argument structs.
#pragma once

#if defined(OPTI_EMULATE)
#include "emu.h"
#else
#include "gfx906.h"
#endif

#include "opti_args.h"
#include "block.h"
#include "a8.h"
#include "qdot.h"
