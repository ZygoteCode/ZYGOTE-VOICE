/* In WebRTC this function chooses fast versions of inner loops for the processor. The voice detector uses none of them (min_max, cross_correlation, downsample_fast), so here there is nothing to choose.
   This file belongs to ZYGOTE VOICE; everything in webrtc/ is as published. */
#include "webrtc/common_audio/signal_processing/include/signal_processing_library.h"

void WebRtcSpl_Init (void) {}
