#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "control/util.h"
#include "util/sysdef.h"

#ifdef _MSC_VER
#include "corecrt_math_defines.h"
#endif
#ifndef _WIN32
#include <unistd.h>
#endif

/* Inexpensive Constrained Nonlinear Optimal Regulator */

using namespace pdcsu::util;
using namespace pdcsu::units;

namespace pdcsu::control {

namespace icnor_internal {
struct ICNORTuningParameters {
  double z_fudge = 1.0;
  double load_scale = 1.0;
  double friction_scale = 1.0;
  double load_bias_nm = 0.0;
};

struct ICNORLearnerMinInfo {
  double a_nom;
  double nm_to_norm;
  double dmax;
  double err_scale;
};
struct ICNORLearnerStep {
  double n;
  double intent;
  double base;
  double load;
  double fric;
  double pos_err;
  bool active;
};
}  // namespace icnor_internal

/*
 * Online learner with two parts sharing one sample stream:
 * RLS on the discrete motor model
 * Jordan-style RNN residual added to the output
 */
class ICNORLearner {
public:
  static constexpr int kMaxDelay = 4;
  static constexpr int kHist = 3;
  static constexpr int kIn = 6 + kHist + 4;
  static constexpr int kHid = 8;

  ICNORLearner(const std::string &storage_path,
      const icnor_internal::ICNORLearnerMinInfo &info);
  ~ICNORLearner() { waitForIO(); }

  void setStoragePath(const std::string &path);
  std::string storagePath() const;

  void setResidualLimit(double limit) { residual_limit_ = std::abs(limit); }

  double step(const icnor_internal::ICNORLearnerStep &s);

  icnor_internal::ICNORTuningParameters getCurrentTuning() const;
  int delaySteps() const { return best_delay_; }
  bool frozen() const { return frozen_; }

  void loadAsync();
  void saveAsync();

private:
  struct RLS {
    std::array<double, 4> th{};
    std::array<std::array<double, 4>, 4> R{};
    double mse = 1e-4, var = 1e-4;
    void reset(const std::array<double, 4> &theta, double p0) {
      th = theta;
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) R[i][j] = i == j ? 1.0 / p0 : 0.0;
    }
    double nmse() const { return mse / std::max(var, 1e-12); }
    void predict(const std::array<double, 4> &phi, double y) {
      double e = y;
      for (int i = 0; i < 4; ++i) e -= th[i] * phi[i];
      mse += 0.002 * (e * e - mse);
      var += 0.002 * (y * y - var);
    }
    void update(const std::array<double, 4> &phi, double y);
  };
  struct Hist {
    double n = 0, u_eff = 0, intent = 0, load = 0, fric = 0, r = 0;
    bool trainable = false;
    bool saturated = false;
    std::array<double, kIn> in{};
  };

  static constexpr double kStick = 0.01;
  static constexpr double kLr = 0.02;
  static constexpr long kWarm = 400;
  static constexpr long kSaveEvery = 1000;
  static constexpr double kP0 = 1.0;
  static constexpr long kPickDelayAt = 200;
  static constexpr int kSwitchDwell = 500;
  static constexpr double kLambda = 0.998;
  static constexpr double kMaxStepDn = 0.5;
  static constexpr double kFreezeChange = 0.03;
  static constexpr double kUnfreezeRatio = 2.0;

  double a_hat() const;
  double forward(const std::array<double, kIn> &x,
      std::array<double, kHid> *hid = nullptr) const;
  void train(const std::array<double, kIn> &x, double target);
  void pickUpLoaded();
  std::string serialize() const;
  bool deserialize(std::istream &in);
  void waitForIO();

  const icnor_internal::ICNORLearnerMinInfo info_;
  std::array<RLS, kMaxDelay + 1> rls_;
  int best_delay_ = 1;
  int switch_cand_ = -1;
  int switch_count_ = 0;
  std::array<Hist, kMaxDelay + 1> ring_{};
  int head_ = 0;
  long seen_ = 0;
  long rls_updates_ = 0;
  long trained_ = 0;
  double residual_limit_ = 0.1;
  double saved_nmse_ = -1.0;
  long last_checkpoint_ = 0;
  bool frozen_ = false;
  double freeze_nmse_ = 0.0;
  bool have_prev_tuning_ = false;
  icnor_internal::ICNORTuningParameters prev_tuning_;
  std::string last_saved_;

  std::array<std::array<double, kIn>, kHid> W1_{};
  std::array<double, kHid> b1_{}, W2_{};
  double b2_ = 0.0;
  std::array<double, kHist> r_hist_{};

  mutable std::mutex mutex_;
  std::string storage_path_;
  std::unique_ptr<ICNORLearner> pending_;
  std::mutex io_mutex_;
  std::future<void> io_future_;
};

inline ICNORLearner::ICNORLearner(const std::string &storage_path,
    const icnor_internal::ICNORLearnerMinInfo &info)
    : info_(info) {
  for (auto &r : rls_) r.reset({info_.a_nom, info_.a_nom, info_.a_nom, 0.0}, kP0);
  uint32_t seed = 846;
  auto rnd = [&seed] {
    seed = seed * 1664525u + 1013904223u;
    return (seed >> 8) / double(1u << 24) - 0.5;
  };
  for (auto &row : W1_)
    for (auto &w : row) w = rnd() * 0.6;
  setStoragePath(storage_path);
  loadAsync();
}

inline void ICNORLearner::setStoragePath(const std::string &path) {
  std::lock_guard<std::mutex> lock(mutex_);
  storage_path_ = path;
  if (!path.empty() && (path.size() < 8 || path.substr(path.size() - 8) != ".iclearn"))
    storage_path_ += ".iclearn";
}

inline std::string ICNORLearner::storagePath() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return storage_path_;
}

inline void ICNORLearner::RLS::update(const std::array<double, 4> &phi, double y) {
  std::array<double, 4> Rphi{};
  double e = y, s = 0.0;
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) Rphi[i] += R[i][j] * phi[j];
    e -= th[i] * phi[i];
  }
  for (int i = 0; i < 4; ++i) s += phi[i] * Rphi[i];
  const double c = s > 1e-12 ? (1.0 - kLambda) / s : 0.0;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j)
      R[i][j] += phi[i] * phi[j] - c * Rphi[i] * Rphi[j];
  std::array<std::array<double, 4>, 4> L{};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j <= i; ++j) {
      double sum = R[i][j];
      for (int k = 0; k < j; ++k) sum -= L[i][k] * L[j][k];
      if (i == j) {
        if (sum <= 1e-12) return;
        L[i][i] = std::sqrt(sum);
      } else {
        L[i][j] = sum / L[j][j];
      }
    }
  }
  std::array<double, 4> g = phi;
  for (int i = 0; i < 4; ++i) {
    for (int k = 0; k < i; ++k) g[i] -= L[i][k] * g[k];
    g[i] /= L[i][i];
  }
  for (int i = 3; i >= 0; --i) {
    for (int k = i + 1; k < 4; ++k) g[i] -= L[k][i] * g[k];
    g[i] /= L[i][i];
  }
  for (int i = 0; i < 4; ++i) th[i] += g[i] * e;
  th[0] = std::clamp(th[0], 1e-3, 0.95);
  th[1] = std::clamp(th[1], 0.2 * th[0], 5.0 * th[0]);
  th[2] = std::clamp(th[2], 0.0, 5.0 * th[0]);
  th[3] = std::clamp(th[3], -0.3 * th[0], 0.3 * th[0]);
  mse += 0.002 * (e * e - mse);  // ~5 s window at 100 Hz
  var += 0.002 * (y * y - var);
}

inline double ICNORLearner::a_hat() const {
  return std::clamp(rls_[best_delay_].th[0], 1e-3, 0.95);
}

inline icnor_internal::ICNORTuningParameters
ICNORLearner::getCurrentTuning() const {
  icnor_internal::ICNORTuningParameters t;
  if (rls_updates_ < kPickDelayAt) return t;
  const auto &th = rls_[best_delay_].th;
  const double a = a_hat();
  t.z_fudge = std::clamp(
      std::log(1.0 - a) / std::log(1.0 - info_.a_nom), 0.2, 5.0);
  t.load_scale = std::clamp(th[1] / a, 0.2, 5.0);
  t.friction_scale = std::clamp(th[2] / a, 0.0, 5.0);
  t.load_bias_nm = std::clamp(th[3] / a, -0.3, 0.3) / info_.nm_to_norm;
  return t;
}

inline double ICNORLearner::forward(
    const std::array<double, kIn> &x, std::array<double, kHid> *hid) const {
  double out = b2_;
  for (int i = 0; i < kHid; ++i) {
    double z = b1_[i];
    for (int j = 0; j < kIn; ++j) z += W1_[i][j] * x[j];
    const double h = std::tanh(z);
    if (hid) (*hid)[i] = h;
    out += W2_[i] * h;
  }
  return out;
}

inline void ICNORLearner::train(const std::array<double, kIn> &x, double target) {
  std::array<double, kHid> h{};
  const double g = std::clamp(forward(x, &h) - target, -0.05, 0.05) * kLr;
  b2_ -= g;
  for (int i = 0; i < kHid; ++i) {
    const double gz = g * W2_[i] * (1.0 - h[i] * h[i]);
    W2_[i] -= g * h[i];
    b1_[i] -= gz;
    for (int j = 0; j < kIn; ++j) W1_[i][j] -= gz * x[j];
  }
  ++trained_;
}

inline double ICNORLearner::step(const icnor_internal::ICNORLearnerStep &s) {
  pickUpLoaded();
  if (!std::isfinite(s.n) || !std::isfinite(s.base) ||
      !std::isfinite(s.intent))
    return 0.0;
  auto at = [this](int back) -> Hist & {
    return ring_[(head_ - back + 2 * (kMaxDelay + 1)) % (kMaxDelay + 1)];
  };

  if (seen_ > kMaxDelay) {
    const Hist &prev = at(0);
    const double dn = s.n - prev.n;
    bool saturated = false;
    for (int d = 0; d <= kMaxDelay; ++d) saturated |= at(d).saturated;
    if ((std::abs(prev.n) > kStick || std::abs(s.n) > kStick) && !saturated &&
        std::abs(dn) < kMaxStepDn) {
      for (int d = 0; d <= kMaxDelay; ++d) {
        const std::array<double, 4> phi{
            at(d).u_eff - prev.n, -prev.load, -prev.fric, -1.0};
        if (frozen_) rls_[d].predict(phi, dn);
        else rls_[d].update(phi, dn);
      }
      ++rls_updates_;
      if (frozen_ &&
          rls_[best_delay_].nmse() > kUnfreezeRatio * freeze_nmse_) {
        frozen_ = false;
        have_prev_tuning_ = false;
      }
      if (rls_updates_ == kPickDelayAt) {
        for (int d = 0; d <= kMaxDelay; ++d)
          if (rls_[d].mse < rls_[best_delay_].mse) best_delay_ = d;
      } else if (rls_updates_ > kPickDelayAt) {
        int cand = best_delay_;
        for (int d = 0; d <= kMaxDelay; ++d)
          if (rls_[d].mse < 0.8 * rls_[cand].mse) cand = d;
        if (cand == best_delay_) {
          switch_count_ = 0;
        } else if (cand != switch_cand_) {
          switch_cand_ = cand;
          switch_count_ = 1;
        } else if (++switch_count_ >= kSwitchDwell) {
          best_delay_ = cand;
          switch_count_ = 0;
        }
      }
      const Hist &j = at(best_delay_);
      if (!frozen_ && j.trainable && residual_limit_ > 0.0 &&
          rls_updates_ >= kPickDelayAt) {
        const double a = a_hat();
        const double e = dn - a * (j.intent - prev.n);
        train(j.in, std::clamp(j.r - e / a, -residual_limit_, residual_limit_));
      }
    }
  }

  const auto t = getCurrentTuning();
  std::array<double, kIn> x{s.intent, s.n, s.intent - s.n,
      std::tanh(s.pos_err / info_.err_scale), std::tanh(s.n / kStick), 1.0};
  for (int i = 0; i < kHist; ++i) x[6 + i] = r_hist_[i] * 10.0;
  x[6 + kHist] = std::clamp(t.z_fudge - 1.0, -3.0, 3.0);
  x[7 + kHist] = std::clamp(t.load_scale - 1.0, -3.0, 3.0);
  x[8 + kHist] = std::clamp(t.friction_scale - 1.0, -3.0, 3.0);
  x[9 + kHist] = t.load_bias_nm * info_.nm_to_norm * 10.0;

  double r = 0.0;
  if (s.active && residual_limit_ > 0.0) {
    const double gate = std::min(1.0, double(trained_) / kWarm);
    r = std::clamp(gate * forward(x), -residual_limit_, residual_limit_);
    if (!std::isfinite(r)) r = 0.0;
  }

  const double u = s.base + r;
  const double u_out = std::clamp(u, -1.0, 1.0);
  const double u_eff = std::clamp(u_out, s.n - info_.dmax, s.n + info_.dmax);
  head_ = (head_ + 1) % (kMaxDelay + 1);
  at(0) = Hist{s.n, u_eff, s.intent, s.load, s.fric, r,
      s.active && std::abs(u_eff - u) < 1e-9, std::abs(u_eff - u_out) > 1e-9,
      x};
  ++seen_;
  std::rotate(r_hist_.rbegin(), r_hist_.rbegin() + 1, r_hist_.rend());
  r_hist_[0] = r;

  if (rls_updates_ > 0 && rls_updates_ % kSaveEvery == 0 &&
      rls_updates_ != last_checkpoint_) {
    last_checkpoint_ = rls_updates_;
    const double nm = rls_[best_delay_].nmse();
    const auto t = getCurrentTuning();
    if (!frozen_ && have_prev_tuning_ && rls_updates_ > kPickDelayAt) {
      auto rel = [](double a, double b) {
        return std::abs(a - b) / std::max(std::abs(b), 1e-6);
      };
      if (rel(t.z_fudge, prev_tuning_.z_fudge) < kFreezeChange &&
          rel(t.load_scale, prev_tuning_.load_scale) < kFreezeChange &&
          rel(t.friction_scale, prev_tuning_.friction_scale) < kFreezeChange) {
        frozen_ = true;
        freeze_nmse_ = nm;
      }
    }
    prev_tuning_ = t;
    have_prev_tuning_ = true;
    if (saved_nmse_ < 0.0 || nm <= 1.25 * saved_nmse_) {
      saved_nmse_ = nm;
      last_saved_ = serialize();
      saveAsync();
    } else if (nm > 2.0 * saved_nmse_ && !last_saved_.empty()) {
      std::istringstream in(last_saved_);
      deserialize(in);
      frozen_ = false;
      have_prev_tuning_ = false;
    } else {
      saved_nmse_ *= 1.1;
    }
  }
  return r;
}

inline std::string ICNORLearner::serialize() const {
  std::ostringstream o;
  o << std::setprecision(17) << "icnor-rnn3 " << best_delay_ << ' '
    << rls_updates_ << ' ' << trained_;
  for (double v : rls_[best_delay_].th) o << ' ' << v;
  for (const auto &row : W1_)
    for (double v : row) o << ' ' << v;
  for (double v : b1_) o << ' ' << v;
  for (double v : W2_) o << ' ' << v;
  o << ' ' << b2_ << ' ' << saved_nmse_ << '\n';
  return o.str();
}

inline bool ICNORLearner::deserialize(std::istream &in) {
  std::string tag;
  std::array<double, 4> th{};
  if (!(in >> tag) || tag != "icnor-rnn3") return false;
  if (!(in >> best_delay_ >> rls_updates_ >> trained_)) return false;
  for (double &v : th) in >> v;
  for (auto &row : W1_)
    for (double &v : row) in >> v;
  for (double &v : b1_) in >> v;
  for (double &v : W2_) in >> v;
  in >> b2_ >> saved_nmse_;
  if (!in || best_delay_ < 0 || best_delay_ > kMaxDelay) return false;
  for (auto &r : rls_) r.reset(th, 0.1 * kP0);  // trust saved values more
  return true;
}

inline void ICNORLearner::pickUpLoaded() {
  std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
  if (!lock || !pending_) return;
  const auto &p = *pending_;
  rls_ = p.rls_;
  best_delay_ = p.best_delay_;
  rls_updates_ = p.rls_updates_;
  trained_ = p.trained_;
  W1_ = p.W1_;
  b1_ = p.b1_;
  W2_ = p.W2_;
  b2_ = p.b2_;
  saved_nmse_ = p.saved_nmse_;
  last_checkpoint_ = rls_updates_;
  last_saved_ = serialize();
  pending_.reset();
}

inline void ICNORLearner::waitForIO() {
  std::future<void> worker;
  {
    std::lock_guard<std::mutex> lock(io_mutex_);
    worker = std::move(io_future_);
  }
  if (worker.valid()) worker.get();
}

inline void ICNORLearner::loadAsync() {
  const std::string path = storagePath();
  if (path.empty()) return;
  waitForIO();
  std::lock_guard<std::mutex> io_lock(io_mutex_);
  io_future_ = std::async(std::launch::async, [this, path] {
    std::ifstream in(path);
    if (!in.is_open()) return;
    auto loaded = std::make_unique<ICNORLearner>("", info_);
    if (!loaded->deserialize(in)) return;
    std::lock_guard<std::mutex> lock(mutex_);
    pending_ = std::move(loaded);
  });
}

inline void ICNORLearner::saveAsync() {
  const std::string path = storagePath();
  if (path.empty()) return;
  std::lock_guard<std::mutex> io_lock(io_mutex_);
  if (io_future_.valid() &&
      io_future_.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
    return;  // never block the control loop on disk
  io_future_ = std::async(std::launch::async, [path, data = serialize()] {
    const std::string tmp = path + ".tmp";
    std::FILE *f = std::fopen(tmp.c_str(), "w");
    if (!f) return;
    bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size() &&
              std::fflush(f) == 0;
#ifndef _WIN32
    ok = ok && fsync(fileno(f)) == 0;
#endif
    ok = std::fclose(f) == 0 && ok;
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, path, ec);
  });
}

}  // namespace pdcsu::control

namespace pdcsu::control::icnor_internal {

using ::pdcsu::control::ICNORLearner;

class ICNOR {
private:
  double Z;  // Z = τ_max / (J * w_f)

  double x0, v0;
  double T, P;

  double v_max;
  double sysvmax;

  double control_period;

  double tau_max_nominal_;
  double inertia_nominal_;
  double free_speed_nominal_;

  double z_fudge_ = 1.0;
  double load_scale_ = 1.0;
  double friction_scale_ = 1.0;
  int coarse_steps_ = 8;
  int fine_steps_ = 10;
  double beta_range_ = 80000.0;
  double max_allow_margin_ = 2.0;

  // Solver constants
  double t_lo_init = 1e-6, t_hi_init = 4.0;
  const int time_bisect_iters = 7;
  const double tolerance = 1e-7;

  // Precomputed constants
  double invZ, invZ2, invZ3, invZ4;

  // Control parameters
  double tstar = 0.0, zeta = 0.0, alpha = 0.0, beta = 0.0, gamma = 0.0;
  double alphaS = 0.0, betaS = 0.0, gammaS = 0.0;

  ICNORTuningParameters tuning_params_;

  double last_t_hi_init_ = 0.0;
  double last_t_lo_init_ = 0.0;
  double last_distance_to_target_ = 0.0;
  double last_control_peak_ = 0.0;
  double last_beta_abs_ = 0.0;
  double last_gamma_abs_ = 0.0;
  bool last_saturated_ = false;
  bool last_feasible_ = true;

public:
  double getZ() const {
    return tau_max_nominal_ / (inertia_nominal_ * free_speed_nominal_);
  }

private:
  inline void findZ_and_inverses(double tau_max, double J, double w_f) {
    if (tau_max <= 0.0 || J <= 0.0 || w_f <= 0.0) {
      std::ostringstream oss;
      oss << "Invalid parameters for findZ: tau_max=" << tau_max << " J=" << J
          << " w_f=" << w_f;
      throw std::runtime_error(oss.str());
    }
    Z = tau_max / (J * w_f);
    invZ = 1.0 / Z;
    invZ2 = invZ * invZ;
    invZ3 = invZ2 * invZ;
    invZ4 = invZ3 * invZ;
  }

  inline void recomputeZ() {
    findZ_and_inverses(
        tau_max_nominal_ * z_fudge_, inertia_nominal_, free_speed_nominal_);
  }

  struct ControlEvalContext {
    double t;
    double t2;
    double t3;
    double tmid;
    double tmid2;
    double tmid3;
    double max_allow;
  };

  inline ControlEvalContext make_control_eval_context(
      double t, double max_allow) const {
    const double t2 = t * t;
    const double t3 = t2 * t;
    const double tmid = 0.5 * t;
    const double tmid2 = tmid * tmid;
    return ControlEvalContext{t, t2, t3, tmid, tmid2, tmid2 * tmid, max_allow};
  }

  inline void updateTimingBounds() {
    last_distance_to_target_ = std::fabs(T - x0);
    const double denom = std::max(v_max, 1e-6);
    double base_hi =
        std::min(3.0, 1.35 * (last_distance_to_target_ / denom) + 0.35);

    constexpr double kMinBaseHi = 0.15;
    base_hi = std::max(base_hi, kMinBaseHi);
    t_hi_init = base_hi;

    t_lo_init = std::max(0.0, 0.5 * t_hi_init - 0.5);
    last_t_hi_init_ = t_hi_init;
    last_t_lo_init_ = t_lo_init;
  }

  // Computes the maximum control target ICNOR attempts to apply
  inline double max_control_target(const ControlEvalContext &ctx,
      double zeta_val, double alpha_val, double beta_val,
      double gamma_val) const {
    double vmax_ = fabs(zeta_val);
    if (vmax_ > ctx.max_allow) return vmax_;

    double end_val = fabs(
        zeta_val + alpha_val * ctx.t + beta_val * ctx.t2 + gamma_val * ctx.t3);
    if (end_val > ctx.max_allow) return end_val;
    vmax_ = std::max(vmax_, end_val);

    double mid_val = fabs(zeta_val + alpha_val * ctx.tmid +
                          beta_val * ctx.tmid2 + gamma_val * ctx.tmid3);
    if (mid_val > ctx.max_allow) return mid_val;
    vmax_ = std::max(vmax_, mid_val);

    return vmax_;
  }

  struct SolveContext {
    double M00;
    double M01;
    double M10;
    double M11;
    double det;
    double rhs0_const;
    double rhs0_beta;
    double rhs0_gamma;
    double rhs1_const;
    double rhs1_beta;
    double rhs1_gamma;
  };

  struct SolverOutput {
    double zeta;
    double alpha;
    double beta;
    double gamma;
    double peak;
    double beta_abs;
    double gamma_abs;
    bool saturated;
  };

  inline SolveContext make_solve_context(double t) const {
    const double t2 = t * t;
    const double t3 = t2 * t;
    const double t4 = t3 * t;
    const double K = exp(-Z * t);
    const double one_minus_K = 1.0 - K;

    SolveContext ctx{};
    ctx.M00 = Z * t - 1.0 + K;
    ctx.M01 = 0.5 * Z * t2 - t + one_minus_K * invZ;
    ctx.M10 = one_minus_K;
    ctx.M11 = t + invZ * (K - 1.0);
    ctx.det = ctx.M00 * ctx.M11 - ctx.M01 * ctx.M10;

    const double T_at_t = T + P * t;
    ctx.rhs0_const = Z * (T_at_t - x0) - v0 * one_minus_K;
    ctx.rhs0_beta =
        -(t3 * Z / 3.0) + t2 - 2.0 * t * invZ + 2.0 * invZ2 * one_minus_K;
    ctx.rhs0_gamma = (-Z * t4 / 4.0) + t3 - 3.0 * t2 * invZ + 6.0 * t * invZ2 -
                     6.0 * invZ3 * one_minus_K;

    ctx.rhs1_const = P - v0 * K;
    ctx.rhs1_beta = -t2 + 2.0 * t * invZ - 2.0 * invZ2 + 2.0 * K * invZ2;
    ctx.rhs1_gamma =
        -t3 + 3.0 * t2 * invZ - 6.0 * t * invZ2 + 6.0 * invZ3 - 6.0 * K * invZ3;
    return ctx;
  }

  // Solves for zeta and alpha, given beta and gamma
  inline std::optional<std::pair<double, double>> solve_zeta_alpha(
      double beta, double gamma, const SolveContext &ctx) {
    if (fabs(ctx.det) < tolerance) return std::nullopt;

    double rhs0 =
        ctx.rhs0_const + beta * ctx.rhs0_beta + gamma * ctx.rhs0_gamma;
    double rhs1 =
        ctx.rhs1_const + beta * ctx.rhs1_beta + gamma * ctx.rhs1_gamma;

    zeta = (rhs0 * ctx.M11 - ctx.M01 * rhs1) / ctx.det;
    alpha = (ctx.M00 * rhs1 - rhs0 * ctx.M10) / ctx.det;
    return std::make_pair(zeta, alpha);
  }

  // Solves the system, if possible in the specified time
  inline std::optional<SolverOutput> solve_if_feasible(double t) {
    if (t <= 0.0) return std::nullopt;
    std::optional<SolverOutput> best_sol;

    const int coarse_steps = std::max(4, coarse_steps_);
    const int fine_steps = std::max(4, fine_steps_);
    const double b_range = std::max(1000.0, beta_range_);
    double best_b_real = 0.0;
    double min_b_abs = std::numeric_limits<double>::max();
    double best_peak = std::numeric_limits<double>::infinity();

    const SolveContext ctx = make_solve_context(t);
    if (fabs(ctx.det) < tolerance) return std::nullopt;

    const double denom = std::max(v_max, 1e-6);
    const double coarse_sign = -std::copysign(1.0, T - x0 - 10.0 * v0 / denom);
    const double max_allow = v_max + max_allow_margin_;
    const ControlEvalContext control_ctx =
        make_control_eval_context(t, max_allow);

    constexpr double kBestAbsGoal = 1e-6;

    auto try_candidate = [&](double b_real, double g_real, double z, double a) {
      double candidate_peak =
          max_control_target(control_ctx, z, a, b_real, g_real);
      if (candidate_peak > max_allow) return false;
      double b_abs = std::fabs(b_real);
      bool better = (b_abs < min_b_abs - 1e-15) ||
                    (std::fabs(b_abs - min_b_abs) <= 1e-12 &&
                        candidate_peak < best_peak - 1e-12);
      if (better) {
        min_b_abs = b_abs;
        best_peak = candidate_peak;
        best_b_real = b_real;
        best_sol = SolverOutput{z, a, b_real, g_real, candidate_peak, b_abs,
            std::fabs(g_real), candidate_peak >= v_max};
        return true;
      }
      return false;
    };

    bool coarse_done = false;
    for (int i = 0; i <= coarse_steps && !coarse_done; ++i) {
      double b = b_range * i / coarse_steps;
      double g = 0.5 * b;
      double b_real = b * coarse_sign;
      double g_real = g * coarse_sign;
      auto sol = solve_zeta_alpha(b_real, g_real, ctx);
      if (!sol) continue;
      auto [z, a] = *sol;
      if (try_candidate(b_real, g_real, z, a)) {
        if (min_b_abs <= kBestAbsGoal && best_sol) { return best_sol; }
        if (std::fabs(std::fabs(b_real) - b) <= 1e-12) { coarse_done = true; }
      }
    }

    if (min_b_abs < std::numeric_limits<double>::max()) {
      double fine_b_range = b_range / std::max(1, coarse_steps);
      const double fine_sign = -std::copysign(1.0, T - x0);
      const double base_b = (fine_sign == 0.0) ? 0.0 : best_b_real / fine_sign;
      const double fine_step =
          fine_steps > 0 ? fine_b_range / fine_steps : fine_b_range;
      int max_offset = fine_steps;
      double base_abs = std::fabs(base_b);
      double search_limit = base_abs + min_b_abs;
      if (fine_step > 0.0) {
        max_offset = std::min(
            fine_steps, static_cast<int>(std::ceil(search_limit / fine_step)));
      }
      bool finished = false;
      for (int i = -max_offset; i <= max_offset && !finished; ++i) {
        if (i != 0 && fine_step > 0.0) {
          double delta = std::fabs(i * fine_step);
          double min_possible = std::fabs(std::fabs(base_b) - delta);
          if (min_possible >= min_b_abs - 1e-15) { continue; }
        }
        const int sign_count = (i == 0) ? 1 : 2;
        for (int idx = 0; idx < sign_count && !finished; ++idx) {
          int sign = (idx == 0) ? 1 : -1;
          double b = base_b + sign * i * fine_step;
          double g = 0.5 * b;
          double b_real = b * fine_sign;
          double g_real = g * fine_sign;
          auto sol = solve_zeta_alpha(b_real, g_real, ctx);
          if (!sol) continue;
          auto [z, a] = *sol;
          if (try_candidate(b_real, g_real, z, a) &&
              min_b_abs <= kBestAbsGoal && best_sol) {
            finished = true;
            break;
          }
        }
      }
    }

    return best_sol;
  }

public:
  std::tuple<double, double, double, double, double> optimize() {
    double t_lo = t_lo_init, t_hi = t_hi_init;

    auto feas_hi = solve_if_feasible(t_hi);
    if (!feas_hi) {
      if (T > x0) {
        this->zeta = v_max;
      } else {
        this->zeta = -v_max;
      }
      this->alphaS = this->betaS = this->gammaS = 0.0;
      this->tstar = 1000.0;
      last_feasible_ = false;
      last_control_peak_ = std::fabs(this->zeta);
      last_beta_abs_ = 0.0;
      last_gamma_abs_ = 0.0;
      last_saturated_ = true;
      return std::make_tuple(
          1000.0, this->zeta, this->alphaS, this->betaS, this->gammaS);
    }

    SolverOutput best_output = *feas_hi;
    double best_time = t_hi;
    last_feasible_ = true;

    for (int i = 0; i < time_bisect_iters; i++) {
      double t_mid = 0.5 * (t_lo + t_hi);
      auto feas_mid = solve_if_feasible(t_mid);
      if (feas_mid) {
        t_hi = t_mid;
        best_output = *feas_mid;
        best_time = t_mid;
      } else {
        t_lo = t_mid;
      }
    }

    this->tstar = std::max(best_time, control_period);
    this->zeta = best_output.zeta;
    this->alpha = best_output.alpha;
    this->beta = best_output.beta;
    this->gamma = best_output.gamma;
    this->alphaS = best_output.alpha;
    this->betaS = best_output.beta;
    this->gammaS = best_output.gamma;
    last_control_peak_ = best_output.peak;
    last_beta_abs_ = best_output.beta_abs;
    last_gamma_abs_ = best_output.gamma_abs;
    last_saturated_ = best_output.saturated;
    return std::make_tuple(
        this->tstar, this->zeta, this->alphaS, this->betaS, this->gammaS);
  }

  void applyTuningParameters(const ICNORTuningParameters &params) {
    ICNORTuningParameters tuned = params;
    tuned.z_fudge = std::clamp(tuned.z_fudge, 0.2, 5.0);
    tuned.load_scale = std::clamp(tuned.load_scale, 0.2, 5.0);
    tuned.friction_scale = std::clamp(tuned.friction_scale, 0.0, 5.0);
    tuning_params_ = tuned;
    z_fudge_ = tuning_params_.z_fudge;
    load_scale_ = tuning_params_.load_scale;
    friction_scale_ = tuning_params_.friction_scale;
    recomputeZ();
    updateTimingBounds();
  }

  const ICNORTuningParameters &getTuningParameters() const {
    return tuning_params_;
  }

  bool hasValidSolution() const { return last_feasible_; }

  double getTstar() const { return tstar; }
  double getZeta() const { return zeta; }
  double getAlpha() const { return alphaS; }
  double getBeta() const { return betaS; }
  double getGamma() const { return gammaS; }

  ICNOR(BasePlant def_sys, radps_t v_max)
      : x0(0.0),
        v0(0.0),
        T(0.0),
        P(0.0),
        v_max(v_max.value()),
        sysvmax(radps_t(def_sys.def_bldc.free_speed).value()),
        control_period(second_t(def_sys.control_period).value()),
        tau_max_nominal_(def_sys.def_bldc.stall_torque.value()),
        inertia_nominal_(def_sys.inertia.value()),
        free_speed_nominal_(radps_t(def_sys.def_bldc.free_speed).value()) {
    recomputeZ();
    zeta = alphaS = betaS = gammaS = 0.0;
    updateTimingBounds();
  }

  void setTarget(radian_t T, radps_t P) {
    this->T = T.value();
    this->P = P.value();
    updateTimingBounds();
  }

  void setState(radian_t x0, radps_t v0) {
    this->x0 = x0.value();
    this->v0 = v0.value();
    updateTimingBounds();
  }

  void setTargetAndState(radian_t T, radps_t P, radian_t x0, radps_t v0) {
    setTarget(T, P);
    setState(x0, v0);
  }

  double getImmediateOutput() { return getProjectedOutput(1)[0]; }

  double computeAverageUkOverInterval(double t, double dt) {
    auto integral_poly = [&](double a, double b) {
      double b2 = b * b, a2 = a * a;
      double b3 = b2 * b, a3 = a2 * a;
      double b4 = b3 * b, a4 = a3 * a;
      return zeta * (b - a) + 0.5 * alphaS * (b2 - a2) +
             (1.0 / 3.0) * betaS * (b3 - a3) + 0.25 * gammaS * (b4 - a4);
    };

    double t0 = t;
    double t1 = t + dt;

    if (t1 <= tstar) {
      double integral = integral_poly(t0, t1);
      double avg = integral / dt;
      return avg / sysvmax;
    }

    if (t0 >= tstar) { return (P / sysvmax); }

    double integral_before = integral_poly(t0, tstar);
    double integral_after = P * (t1 - tstar);
    double integral_total = integral_before + integral_after;
    double avg = integral_total / dt;
    return avg / sysvmax;
  }

  double desaturate(
      double dist_to_target, double desat_thresh, double inner_desat) {
    const double x = std::abs(dist_to_target);

    const double a = inner_desat;
    const double b = 0.6;

    const double k1 = 7.8 / desat_thresh;
    const double k2 = 7.8 / desat_thresh;

    const double r0 = b * (1.0 - std::tanh(k2 * desat_thresh)) * 0.5;

    const double scale = 1.0 / (1.0 - r0);

    const double raw = a * std::tanh(k1 * x) +
                       b * (std::tanh(k2 * (x - desat_thresh)) + 1.0) * 0.5;

    return scale * (raw - r0);
  }

  std::vector<double> getProjectedOutput(
      int steps, double desat_thresh = 15.0, double inner_desat = 0.45) {
    std::vector<double> output(steps);

    double x = x0;
    double v = v0;
    double dt = control_period;

    double K = std::exp(-Z * dt);

    double t = steps <= 1 ? 0.0 : control_period * 0.5;
    for (int i = 0; i < steps; ++i) {
      double uk = computeAverageUkOverInterval(t, dt) * sysvmax;

      output[i] = uk / sysvmax;
      const double dist_to_target = std::abs(x - T);
      if (dist_to_target < desat_thresh) {
        const double P_normalized = P / sysvmax;
        const double scale =
            desaturate(dist_to_target, desat_thresh, inner_desat);
        output[i] = output[i] * scale + P_normalized * (1.0 - scale);
      }

      double v_next = v * K + uk * (1.0 - K);
      double x_next = x + (1.0 - K) / Z * v + uk * (dt - (1.0 - K) / Z);

      v = v_next;
      x = x_next;
      t += dt;
    }

    return output;
  }

  std::vector<double> getProjectedOutput(
      ms_t duration, double desat_thresh = 15.0, double inner_desat = 0.45) {
    int steps = static_cast<int>(duration.value() / control_period);
    return getProjectedOutput(steps, desat_thresh, inner_desat);
  }
};

}

using namespace pdcsu::control::icnor_internal;

namespace pdcsu::control {

class ICNORPositionControl {
private:
  BasePlant plant;
  FFModel ffModel;
  SymmetricHysteresis hys;
  PositionErrorAccumulator pos_accumulator_;

  amp_t current_limit;
  double scaling_factor = 1.0;
  radian_t desat_thresh = 15.0_rad_;
  double inner_desat = 0.45;

  std::shared_ptr<ICNORLearner> learner_;
  std::unique_ptr<ICNOR> icnor;

  unsigned int projection_horizon = 3U;

  radian_t T_ = 0_rad_;
  radps_t P_ = 0_radps_;

  std::vector<double> projected_output_;

  size_t projection = 0U;

public:
  ICNORPositionControl(BasePlant plant)
      : plant(plant),
        ffModel(plant),
        hys(0.02_rad_, 0.05_rad_),
        current_limit(plant.def_bldc.stall_current),
        learner_(nullptr),
        icnor(constructICNOR(plant.def_bldc.free_speed * 0.85)) {}

  /* NOTE: call attachLearner after setting constraints */
  std::shared_ptr<ICNORLearner> attachLearner(const std::string &storage_path) {
    const double wr = (plant.def_bldc.operating_voltage /
                       plant.def_bldc.stall_current).value();
    const double rc = plant.circuit_res.value();
    const double tau = plant.def_bldc.stall_torque.value() * wr / (wr + rc);
    const double Z = tau / (plant.inertia.value() *
                               radps_t(plant.def_bldc.free_speed).value());
    learner_ = std::make_shared<ICNORLearner>(storage_path,
        ICNORLearnerMinInfo{
            1.0 - std::exp(-Z * second_t(plant.control_period).value()),
            1.0 / tau,
            (current_limit / plant.def_bldc.stall_current).value() *
                (wr + rc) / wr,
            std::max(desat_thresh.value() * 0.5, 1e-3)});
    return learner_;
  }

  void setConstraints(radps_t v_max, amp_t current_limit) {
    if (learner_) {
      throw std::runtime_error("Call ICNORPositionControl::setConstraints "
                               "prior to attaching ICNORLearner");
    }

    this->current_limit = current_limit;
    icnor = constructICNOR(v_max);

    ohm_t ir =
        (plant.def_bldc.operating_voltage / plant.def_bldc.stall_current);

    nm_t sys_tau_max =
        plant.def_bldc.stall_torque * ir / (plant.circuit_res + ir);

    double ir_value = ir.value();
    double circuit_res_value = plant.circuit_res.value();
    double min_denom = std::min(plant.def_bldc.stall_current.value(),
        plant.def_bldc.stall_current.value() * (circuit_res_value + ir_value) /
            ir_value);
    double adjusted_tau = (plant.def_bldc.stall_torque.value() *
                           current_limit.value() / min_denom);
    constexpr double kMinTorque = 1e-3;
    if (adjusted_tau < kMinTorque) adjusted_tau = kMinTorque;

    double original_sys_tau_max = sys_tau_max.value();
    scaling_factor = adjusted_tau / original_sys_tau_max;
    scaling_factor = std::min(scaling_factor, 1.0);
  }

  void setDesaturationThresh(radian_t thresh, double inner_desat_frac = 0.45) {
    desat_thresh = std::clamp(thresh, 0.0_rad_, 35.0_rad_);
    inner_desat = std::clamp(inner_desat_frac, 0.0, 1.0);
  }

  void setProjectionHorizon(unsigned int horizon) {
    this->projection_horizon = horizon;
  }

  void setTolerance(radian_t inner, radian_t outer) {
    hys.setTolerance(inner, outer);
  }

  double getOutput(radian_t T, radps_t P, radian_t x0, radps_t v0) {
    constexpr double kPosReoptThreshold = 0.001;
    constexpr double kVelReoptThreshold = 0.005;
    if (projected_output_.size() == 0U ||
        u_abs(T - T_) > radian_t(kPosReoptThreshold) ||
        u_abs(P - P_) > radps_t(kVelReoptThreshold) ||
        projection >= projected_output_.size() - 1) {
      pos_accumulator_.reset();
      if (learner_) { icnor->applyTuningParameters(learner_->getCurrentTuning()); }
      icnor->setTargetAndState(T, P, x0, v0);
      icnor->optimize();
      const auto &tuning = icnor->getTuningParameters();
      ffModel.setLoadAdjustments(
          tuning.load_scale, tuning.load_bias_nm, tuning.friction_scale);
      projected_output_ = icnor->getProjectedOutput(
          projection_horizon, desat_thresh.value(), inner_desat);
      projection = 0U;
      T_ = T;
      P_ = P;
    }

    double orig_output = projected_output_[projection++];

    const double v0_normalized =
        v0.value() / radps_t(plant.def_bldc.free_speed).value();
    const double v0_abs_normalized = std::fabs(v0_normalized);

    const double velocity_dependent_scale =
        scaling_factor +
        (1.0 - scaling_factor) * std::min(1.0, v0_abs_normalized);
    orig_output = (orig_output - v0_normalized) * velocity_dependent_scale +
                  v0_normalized;

    bool cut = hys.cut(T, x0);
    const radian_t pos_error = T - x0;
    const radian_t activation_threshold = desat_thresh * 0.5;
    const second_t control_period_sec = plant.control_period;
    const double main_output =
        (cut ? (P / radps_t(plant.def_bldc.free_speed)).value() : orig_output) +
        ffModel.FF(x0, v0, orig_output, cut);
    const double accumulator_output =
        cut ? 0.0
            : pos_accumulator_.update(pos_error, v0, control_period_sec,
                  activation_threshold, main_output);

    double residual = 0.0;
    if (learner_) {
      const double n = v0_normalized;
      const double wr = (plant.def_bldc.operating_voltage /
                         plant.def_bldc.stall_current).value();
      const double tau_norm = (plant.circuit_res.value() + wr) /
                              (wr * plant.def_bldc.stall_torque.value());
      const nm_t visc = u_copysign(plant.viscous_damping * u_abs(v0), v0);
      residual = learner_->step(ICNORLearnerStep{n,
          orig_output + accumulator_output, main_output + accumulator_output,
          (plant.load_function(x0, v0) + visc).value() * tau_norm,
          plant.friction.value() * tau_norm * std::tanh(n / 0.002),
          pos_error.value(), !cut});
    }

    return main_output + accumulator_output + residual;
  }

  bool hasValidSolution() const {
    if (!icnor) return false;
    return icnor->hasValidSolution();
  }

  double getTstar() const {
    if (!icnor) return 0.0;
    return icnor->getTstar();
  }

  double getZeta() const {
    if (!icnor) return 0.0;
    return icnor->getZeta();
  }

  double getAlpha() const {
    if (!icnor) return 0.0;
    return icnor->getAlpha();
  }

  double getBeta() const {
    if (!icnor) return 0.0;
    return icnor->getBeta();
  }

  double getGamma() const {
    if (!icnor) return 0.0;
    return icnor->getGamma();
  }

private:
  std::unique_ptr<ICNOR> constructICNOR(radps_t v_max) {
    DefBLDC bldc2 = plant.def_bldc;
    BasePlant defPlant2 = plant;
    bldc2.stall_current = current_limit;
    double ir =
        (plant.def_bldc.operating_voltage / plant.def_bldc.stall_current)
            .value();

    double adjusted_tau = (bldc2.stall_torque * current_limit /
                           u_min(plant.def_bldc.stall_current,
                               plant.def_bldc.stall_current *
                                   (plant.circuit_res.value() + ir) / ir) *
                           0.95)
                              .value();
    constexpr double kMinTorque = 1e-3;
    if (adjusted_tau < kMinTorque) adjusted_tau = kMinTorque;
    bldc2.stall_torque = nm_t(adjusted_tau);
    defPlant2.def_bldc = bldc2;
    auto instance = std::make_unique<ICNOR>(defPlant2, v_max);
    return instance;
  }
};

}