// ICNOR + learner closed-loop checks against SimBLDC.
// clang++ -std=c++20 -O2 -I. test/icnor_test.cpp -o icnor_test && ./icnor_test
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "pdcsu.h"

using namespace pdcsu;
using namespace pdcsu::control;
using namespace pdcsu::simulation;

static int failures = 0;
static void check(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++failures;
}

struct Scenario {
  std::string name;
  DefLinearSys est;
  DefLinearSys truth;
  meter_t target;
  meter_t tol_inner, tol_outer;
  rpm_t speed_limit;
  amp_t current_limit;
  int max_steps;
};

static DefLinearSys linear(DefBLDC m, int n, UnitDivision<radian_t, meter_t> g,
    double grav, double kg, double fric_n, double visc, ms_t period,
    double ohm) {
  return DefLinearSys(m, n, g, mps2_t(grav), kg_t(kg), newton_t(fric_n),
      UnitDivision<newton_t, rpm_t>(visc), period, ohm_t(ohm));
}

static std::vector<Scenario> scenarios() {
  const DefBLDC neo(105_A_, 1.8_A_, 2.5_Nm_, 5676_rpm_);
  const DefBLDC big(140_A_, 2.5_A_, 3.8_Nm_, 5200_rpm_, 24_V_);
  const DefBLDC fast(90_A_, 1.2_A_, 1.9_Nm_, 6100_rpm_, 12_V_);
  const DefBLDC dual(110_A_, 1.9_A_, 2.2_Nm_, 5600_rpm_, 18_V_);
  const DefBLDC damp(125_A_, 2.2_A_, 3.0_Nm_, 5400_rpm_, 18_V_);
  const auto g_neo = 214.85_rot_ / 262.5_in_;
  const auto g_big = 120_rot_ / 0.75_m_;
  const auto g_fast = 90_rot_ / 0.5_m_;
  const auto g_dual = 150_rot_ / 1.0_m_;
  const auto g_damp = 180_rot_ / 0.9_m_;

  auto exact = [](std::string name, DefLinearSys sys, meter_t tgt,
                   rpm_t vlim, amp_t ilim, int steps) {
    return Scenario{name, sys, sys, tgt, 0.015_m_, 0.03_m_, vlim, ilim, steps};
  };
  return {
      exact("baseline_linear",
          linear(neo, 1, g_neo, 1.0, 3, 11, 0.55 / 5676, 20_ms_, 0.05),
          3.5_m_, 4200_rpm_, 60_A_, 600),
      exact("heavy_payload",
          linear(big, 1, g_big, 2.0, 6.5, 22, 1.1 / 4000, 25_ms_, 0.08), 4_m_,
          3200_rpm_, 22_A_, 700),
      exact("fast_loop",
          linear(fast, 1, g_fast, 2.0, 2.2, 0, 0, 10_ms_, 0.03), 2_m_,
          5600_rpm_, 18_A_, 900),
      exact("dual_motor",
          linear(dual, 2, g_dual, 2.0, 5.0, 10, 0.5 / 4500, 18_ms_, 0.05),
          3_m_, 3200_rpm_, 80_A_, 900),
      exact("high_damping",
          linear(damp, 1, g_damp, 4.9, 4.0, 24, 0, 22_ms_, 0.06), 3_m_,
          4200_rpm_, 36_A_, 900),
      // same motor and gearing mass 3x,
      // friction 2x, gravity and damping all underestimated
      Scenario{"model_mismatch",
          linear(neo, 1, g_neo, 3.0, 3, 11, 0.3 / 5676, 20_ms_, 0.05),
          linear(neo, 1, g_neo, 7.5, 9, 22, 1.2 / 5676, 20_ms_, 0.05), 3_m_,
          0.015_m_, 0.03_m_, 4200_rpm_, 60_A_, 900},
  };
}

static void run_scenario(Scenario &s) {
  ICNORPositionControl ctl(s.est);
  ctl.setProjectionHorizon(4);
  ctl.setConstraints(s.speed_limit, s.current_limit);
  ctl.setTolerance(s.est.toNative(s.tol_inner), s.est.toNative(s.tol_outer));
  ctl.attachLearner("");

  SimBLDC sim(s.truth);
  sim.SetCurrentLimit(s.current_limit);
  const double dt = second_t(s.truth.control_period).value();

  for (double frac : {0.35, 1.0, 0.6, 0.0}) {
    const meter_t target = s.target * frac;
    const radian_t T = s.est.toNative(target);
    int still = 0, steps = 0;
    double err = 0;
    // settled = inside the hold tolerance and nearly stopped for 0.5 s.
    for (; steps < s.max_steps && still * dt < 0.5; ++steps) {
      sim.setControlTarget(
          ctl.getOutput(T, 0_radps_, sim.getPosition(), sim.getVelocity()));
      sim.Tick(s.truth.control_period);
      err = (s.truth.toReal(sim.getPosition()) - target).value();
      const double vel = s.truth.toReal(sim.getVelocity()).value();
      still = (std::abs(err) <= s.tol_outer.value() && std::abs(vel) < 0.02)
                  ? still + 1
                  : 0;
    }
    char msg[160];
    std::snprintf(msg, sizeof msg, "%s -> %.2f m: err %+.1f mm, %.2f s",
        s.name.c_str(), target.value(), err * 1000, steps * dt);
    check(still * dt >= 0.5, msg);
  }
}

static DefArmSys arm(double inertia, double fric, double grav_nm) {
  auto load = [grav_nm](radian_t th, radps_t) {
    return nm_t(grav_nm * std::cos(th.value()));
  };
  return DefArmSys(DefBLDC(366_A_, 2_A_, 7.09_Nm_, 6000_rpm_, 12_V_), 1,
      scalar_t(60.0), load, kgm2_t(inertia), nm_t(fric),
      UnitDivision<nm_t, rpm_t>(0.0), 10_ms_, 0.02_ohm_);
}

// ITAE (arm rad * s^2) of the last of `reps` passes over the targets
static double arm_itae(bool learn, int reps, int *flips = nullptr) {
  DefArmSys truth = arm(0.6, 1.5, 12.0);
  DefArmSys est = arm(0.6 / 2.5, 1.5 / 3.0, 12.0 / 1.4);
  SimBLDC sim(truth);
  sim.SetCurrentLimit(60_A_);
  ICNORPositionControl ctl(est);
  ctl.setConstraints(radps_t(est.def_bldc.free_speed) * 0.85, 60_A_);
  auto learner = learn ? ctl.attachLearner("") : nullptr;
  int last_delay = -1;

  double itae = 0;
  for (int rep = 0; rep < reps; ++rep) {
    itae = 0;
    for (double tgt : {1.2, -0.3, 0.8, 0.0, 1.5, 0.4}) {
      radian_t T = truth.toNative(radian_t(tgt));
      for (int k = 0; k < 250; ++k) {
        sim.setControlTarget(ctl.getOutput(
            T, 0_radps_, sim.getPosition(), sim.getVelocity()));
        sim.Tick(10_ms_);
        if (learner && flips && learner->delaySteps() != last_delay) {
          if (last_delay >= 0) ++*flips;
          last_delay = learner->delaySteps();
        }
        itae += std::abs((T - sim.getPosition()).value() / 60.0) * k * 1e-4;
      }
    }
  }
  return itae;
}

// Learner freezes once settled, and a burst of sensor noise is rolled back.
static void learner_freeze_and_rollback() {
  DefArmSys truth = arm(0.6, 1.5, 12.0);
  DefArmSys est = arm(0.6 / 2.5, 1.5 / 3.0, 12.0 / 1.4);
  ICNORPositionControl ctl(est);
  ctl.setConstraints(radps_t(est.def_bldc.free_speed) * 0.85, 60_A_);
  auto learner = ctl.attachLearner("");
  SimBLDC sim(truth);
  sim.SetCurrentLimit(60_A_);
  std::mt19937 rng(3);
  std::normal_distribution<double> noise(0.0, 1.0);
  auto run = [&](int reps, double vel_noise) {
    for (int rep = 0; rep < reps; ++rep)
      for (double tgt : {1.2, -0.3, 0.8, 0.0, 1.5, 0.4})
        for (int k = 0; k < 250; ++k) {
          sim.setControlTarget(ctl.getOutput(truth.toNative(radian_t(tgt)),
              0_radps_, sim.getPosition(),
              sim.getVelocity() + radps_t(vel_noise * noise(rng))));
          sim.Tick(10_ms_);
        }
  };
  run(16, 0.0);
  check(learner->frozen(), "learner frozen after settling");
  const double z = learner->getCurrentTuning().z_fudge;
  run(2, 60.0);
  run(4, 0.0);
  const double z_after = learner->getCurrentTuning().z_fudge;
  char msg[96];
  std::snprintf(msg, sizeof msg, "noise burst rolled back: z %.3f -> %.3f", z,
      z_after);
  check(std::abs(z_after - z) < 0.05 * z, msg);
}

// Constant friction
static void coulomb_friction_scale() {
  DefArmSys sys = arm(0.6, 6.0, 0.0);
  ICNORPositionControl ctl(sys);
  ctl.setConstraints(radps_t(sys.def_bldc.free_speed) * 0.85, 60_A_);
  auto learner = ctl.attachLearner("");
  const double fs = radps_t(sys.def_bldc.free_speed).value();
  const double wr = (sys.def_bldc.operating_voltage / sys.def_bldc.stall_current).value();
  const double stall = sys.def_bldc.stall_torque.value() * wr /
                       (wr + sys.circuit_res.value());
  const double J = sys.inertia.value(), fr = sys.friction.value();
  double x = 0, w = 0;
  for (int k = 0; k < 6000; ++k) {
    const double t = k * 0.01, T = 30 * std::sin(t), P = 30 * std::cos(t);
    const double u = std::clamp(ctl.getOutput(radian_t(T), radps_t(P),
        radian_t(x), radps_t(w)), -1.0, 1.0);
    for (int i = 0; i < 20; ++i) {
      const double tau = stall * (u - w / fs), h = 0.0005;
      if (w == 0 && std::abs(tau) < fr) break;
      const double w1 = w + h * (tau - std::copysign(fr, w != 0 ? w : tau)) / J;
      x += 0.5 * (w + w1) * h;
      w = w * w1 < 0 ? 0 : w1;
    }
  }
  const double fric = learner->getCurrentTuning().friction_scale;
  char msg[96];
  std::snprintf(msg, sizeof msg, "coulomb friction scale %.2f", fric);
  check(fric > 0.7 && fric < 1.5, msg);
}

int main() {
  for (auto &s : scenarios()) run_scenario(s);
  coulomb_friction_scale();

  int flips = 0;
  const double base = arm_itae(false, 1), learned = arm_itae(true, 3, &flips);
  char msg[96];
  std::snprintf(msg, sizeof msg, "arm learning: ITAE %.3f -> %.3f", base,
      learned);
  check(learned < 0.7 * base, msg);
  std::snprintf(msg, sizeof msg, "arm learning: %d delay switches", flips);
  check(flips <= 1, msg);
  learner_freeze_and_rollback();

  std::printf(failures ? "%d failed\n" : "all passed\n", failures);
  return failures ? 1 : 0;
}
