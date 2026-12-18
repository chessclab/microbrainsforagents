#include "aetheris_safety_controller/safety_core.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <limits>

using namespace aetheris_safety_controller::safety;
static unsigned allocations;
void* operator new(std::size_t n) {
  ++allocations;
  if (void* p=std::malloc(n)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

int main() {
  const double nan=std::numeric_limits<double>::quiet_NaN();
  const double inf=std::numeric_limits<double>::infinity();
  assert(watchdog(50,50,20)==1 && watchdog(60,50,20)==.5 && watchdog(70,50,20)==0);
  assert(watchdog(-1,50,20)==0 && watchdog(nan,50,20)==0);
  assert(separation_speed(.1,1.6,.05,.15,5)==0);
#ifdef AETHERIS_HAVE_NATIVE_GATE
  for (double v : {-1.,0.,.01,2.,49.999,50.,50.001,60.,70.,71.,nan,inf}) {
    for (double ramp : {0.,20.,nan}) {
      assert(std::abs(watchdog(v,50,ramp)-aetheris_rt_cbf_watchdog_scale(v,50,ramp))<1e-12);
    }
    const double native=aetheris_rt_iso15066_ssm_speed(v,1.6,.05,.15,5,0,0);
    assert(std::abs(separation_speed(v,1.6,.05,.15,5)-native)<1e-8);
  }
  for (unsigned i=0;i<22;++i)
    assert(std::abs(blend(i,20)-aetheris_rt_raised_cosine_blend(i,20))<1e-6);
#endif
  Config cfg{50,20,1.6,.05,.15,5,2,0};
  Controller<2> gate;
  double u[2]={6,4}, dq[2]={1,2}, out[2]={};
  bool fail=false;
  auto write=[&](std::size_t i,double value) {
    if (fail && i==1 && value!=0) return false;
    out[i]=value;
    return true;
  };
  auto tick=[&](double now,double seq,double stamp,double sep=2.) {
    return gate.tick(cfg,now,seq,stamp,sep,u,dq,2,write);
  };
  gate.reset(0);
  const auto before=allocations;
  assert(tick(0,0,0)==Status::waiting && out[0]==0);
  assert(tick(1,1,1)==Status::recovering && out[0]==0);
  assert(tick(2,2,2)==Status::tracking && out[0]==6);
  assert(tick(52,2,2)==Status::tracking);
  assert(tick(62,2,2)==Status::decaying && out[0]==2);
  assert(tick(72,2,2)==Status::expired && out[0]==-2);
  assert(tick(73,3,73)==Status::recovering);
  assert(tick(74,4,74)==Status::tracking);
  cfg.fade_steps=20;
  assert(tick(75,5,75,.1)==Status::stop && out[0]==0 && out[1]==0);
  assert(tick(76,4,74)==Status::invalid);
  assert(tick(77,6,78)==Status::invalid);
  assert(tick(78,6,78)==Status::recovering);
  u[0]=7;
  assert(tick(79,6,78)==Status::invalid);
  assert(tick(80,7,80,nan)==Status::invalid);
  assert(tick(81,8,81)==Status::recovering);
  assert(tick(80,9,80)==Status::invalid);
  assert(tick(82,9,82)==Status::invalid);
  gate.reset(100);
  assert(tick(100,9,82)==Status::invalid);
  assert(tick(101,9007199254740992.,101)==Status::invalid);
  assert(tick(102,1,102)==Status::recovering);
  assert(tick(170,2,170)==Status::recovering);
  cfg.fade_steps=0;
  fail=true;
  assert(tick(171,3,171)==Status::write_failed && out[0]==0);
  fail=false;
  dq[1]=nan;
  assert(tick(172,4,172)==Status::invalid && out[0]==0);
  dq[1]=0;
  cfg.damping=inf;
  assert(tick(173,5,173)==Status::invalid);
  cfg.damping=2;
  gate.reset(200);
  assert(tick(201,1,201)==Status::recovering);
  assert(tick(202,2,202,.4)==Status::tracking && out[0]==7);
  assert(tick(203,3,203,2.)==Status::tracking && out[0]==7);
  // Fixed unit-inertia proxy plant. A zero effort request does not prove braking.
  // Check an overflowing damping intermediate and reject a malformed configuration.
  cfg.damping=std::numeric_limits<double>::max();
  dq[0]=4;
  assert(tick(253,3,203,2.)==Status::tracking);
  assert(tick(273,3,203,2.)==Status::invalid && out[0]==0 && out[1]==0);
  cfg.damping=2;
  dq[0]=1;
  gate.reset(200);
  assert(tick(201,1,201)==Status::recovering);
  assert(tick(202,2,202)==Status::tracking);
  std::array<double,2000> times{};
  unsigned misses=0;
  double peak=0;
  for (int i=1;i<=2000;++i) {
    auto begin=std::chrono::steady_clock::now();
    const auto status=tick(203+i,3+i,203+i,i<1000?2.:0.);
    assert(status==(i<1000?Status::tracking:Status::stop));
    if (i>=1000) assert(out[0]==0);
    dq[0]+=out[0]*.001;
    peak=std::max(peak,dq[0]);
    times[i-1]=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count();
    if (times[i-1]>1000) ++misses;
  }
  assert(allocations==before);
  std::sort(times.begin(),times.end());
  std::printf("p50 %.3f us, p99 %.3f us, residual effort %.3f Nm after stop request\n",
              times[999],times[1979],out[0]);
  std::printf("2000 simulated ticks, peak %.3f rad/s, misses %u, zero tracked allocations\n",peak,misses);
}
