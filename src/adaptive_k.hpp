#pragma once

namespace eng {

// Request-local hysteresis for the opt-in Qwen4 K=4 speculative path.
class AdaptiveK {
public:
  explicit AdaptiveK(bool enabled = false, bool patient = false)
      : enabled_(enabled), patient_(patient) { reset(); }

  void reset() {
    capped_ = false;
    wideLow_ = 0;
    narrowGood_ = 0;
  }

  unsigned limit(unsigned requested) const {
    return enabled_ && capped_ && requested == 4 ? 1u : requested;
  }

  void round(unsigned planned, unsigned drafted, unsigned accepted, bool widened = false) {
    if (!enabled_ || planned != 4 || widened) return;
    if (!capped_) {
      if (drafted == 0) return;
      narrowGood_ = 0;
      if (accepted < 2) {
        if (++wideLow_ >= (patient_ ? 3 : 2)) {
          capped_ = true;
          wideLow_ = 0;
        }
      } else {
        wideLow_ = 0;
      }
    } else {
      wideLow_ = 0;
      if (drafted == 1 && accepted == 1) {
        if (++narrowGood_ >= 3) {
          capped_ = false;
          narrowGood_ = 0;
        }
      } else {
        narrowGood_ = 0;
      }
    }
  }

  bool capped() const { return capped_; }

private:
  bool enabled_, patient_;
  bool capped_ = false;
  unsigned wideLow_ = 0;
  unsigned narrowGood_ = 0;
};

} // namespace eng
