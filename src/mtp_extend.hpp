#pragma once

namespace eng {

// HX_MTP_EXTEND=1 can raise the configured Qwen4 four-draft window to six
// after a very confident first proposal. This opt-in override can change
// floating-point execution order and may cause numeric drift.
constexpr bool mtp_extend_guard(float firstPeak, unsigned maxNew,
                                unsigned remCap, unsigned maxVerify) {
  return firstPeak >= 0.99f && firstPeak <= 1.0f &&
         maxNew >= 8 && remCap >= 8 && maxVerify >= 8;
}

} // namespace eng
