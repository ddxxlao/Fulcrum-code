#include "hero/core/adapt_async_default.hpp"

#include <cstdio>
#include <cstring>

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

using hero::core::AdaptAsyncAuto;
using hero::core::AdaptAsyncSelf;
using Action = AdaptAsyncSelf::Action;
using Phase = AdaptAsyncSelf::Phase;

static AdaptAsyncAuto good() {
    AdaptAsyncAuto a;
    a.cuda = a.serve = a.adaptive = a.arena = true;
    return a;
}

static AdaptAsyncSelf::Config cfg0() {
    AdaptAsyncSelf::Config c;
    c.warmup_windows = 0;
    return c;
}

static Action feed(AdaptAsyncSelf& s, int n, double ms, double wait, int tok) {
    Action last = Action::None;
    for (int i = 0; i < n; ++i) {
        const Action a = s.window(ms, wait, tok);
        if (a != Action::None) last = a;
    }
    return last;
}

int main() {
    const char* why = nullptr;

    CHECK(hero::core::adapt_async_self_decides(good(), &why));
    { AdaptAsyncAuto a = good(); a.flag = 0; CHECK(!hero::core::adapt_async_self_decides(a, &why)); CHECK(why && std::strstr(why, "given")); }
    { AdaptAsyncAuto a = good(); a.flag = 1; CHECK(!hero::core::adapt_async_self_decides(a)); }
    { AdaptAsyncAuto a = good(); a.env = 0; CHECK(!hero::core::adapt_async_self_decides(a, &why)); CHECK(why && std::strstr(why, "HERO_ADAPT_ASYNC")); }
    { AdaptAsyncAuto a = good(); a.env = 1; CHECK(hero::core::adapt_async_self_decides(a)); }
    { AdaptAsyncAuto a = good(); a.env = -1; CHECK(hero::core::adapt_async_self_decides(a)); }
    { AdaptAsyncAuto a = good(); a.cuda = false; CHECK(!hero::core::adapt_async_self_decides(a)); }
    { AdaptAsyncAuto a = good(); a.serve = false; CHECK(!hero::core::adapt_async_self_decides(a)); }
    { AdaptAsyncAuto a = good(); a.adaptive = false; CHECK(!hero::core::adapt_async_self_decides(a)); }
    { AdaptAsyncAuto a = good(); a.arena = false; CHECK(!hero::core::adapt_async_self_decides(a)); }
    { AdaptAsyncAuto a = good(); a.multi_gpu = true; CHECK(!hero::core::adapt_async_self_decides(a)); }
    { AdaptAsyncAuto a = good(); a.pipeline_windows = true; CHECK(!hero::core::adapt_async_self_decides(a)); }
    { AdaptAsyncAuto a = good(); a.batch = true; CHECK(!hero::core::adapt_async_self_decides(a)); }
    { AdaptAsyncAuto a = good(); a.peer = true; CHECK(!hero::core::adapt_async_self_decides(a)); }
    { AdaptAsyncAuto a = good(); a.remote_opt = true; CHECK(!hero::core::adapt_async_self_decides(a)); }
    { AdaptAsyncAuto a = good(); a.adapt_overlap = true; CHECK(!hero::core::adapt_async_self_decides(a)); }
    CHECK(!hero::core::adapt_async_self_decides(AdaptAsyncAuto{}));

    {
        AdaptAsyncSelf s;
        CHECK(s.phase() == Phase::Off);
        CHECK(feed(s, 500, 20.0, 5.0, 3) == Action::None);
    }
    {
        AdaptAsyncSelf s(cfg0()); s.arm();
        CHECK(feed(s, 63, 20.0, 0.6, 3) == Action::None);
        CHECK(s.phase() == Phase::Measure);
        CHECK(feed(s, 1, 20.0, 0.6, 3) == Action::None);
        CHECK(s.phase() == Phase::Done && !s.kept());
        CHECK(feed(s, 500, 20.0, 0.6, 3) == Action::None);
    }
    {
        AdaptAsyncSelf s(cfg0()); s.arm();
        CHECK(feed(s, 63, 20.0, 1.4, 3) == Action::None);
        CHECK(s.window(20.0, 1.4, 3) == Action::ToAsync);
        CHECK(s.phase() == Phase::Trial && s.trialing());
        CHECK(s.wait_fraction() > 0.069 && s.wait_fraction() < 0.071);
        CHECK(feed(s, 4 + 63, 18.0, 0.1, 3) == Action::None);
        CHECK(s.window(18.0, 0.1, 3) == Action::None);
        CHECK(s.phase() == Phase::Done && s.kept());
        CHECK(s.trial_ms_per_token() < s.measure_ms_per_token());
    }
    {
        AdaptAsyncSelf s(cfg0()); s.arm();
        CHECK(feed(s, 64, 20.0, 1.4, 3) == Action::ToAsync);
        CHECK(feed(s, 4 + 63, 20.6, 0.1, 3) == Action::None);
        CHECK(s.window(20.6, 0.1, 3) == Action::ToBlocking);
        CHECK(s.phase() == Phase::Done && !s.kept());
        CHECK(feed(s, 1000, 19.6, 0.1, 3) == Action::None);
    }
    {
        AdaptAsyncSelf s(cfg0()); s.arm();
        CHECK(feed(s, 64, 55.0, 4.0, 3) == Action::ToAsync);
        CHECK(feed(s, 4 + 63, 58.0, 0.2, 3) == Action::None);
        CHECK(s.window(58.0, 0.2, 3) == Action::ToBlocking);
    }
    {
        AdaptAsyncSelf s(cfg0()); s.arm();
        CHECK(feed(s, 64, 20.0, 1.4, 3) == Action::ToAsync);
        CHECK(feed(s, 4 + 64, 20.2, 0.1, 3) == Action::None);
        CHECK(s.kept());
    }
    {
        AdaptAsyncSelf s(cfg0()); s.arm();
        CHECK(feed(s, 64, 100.0, 5.0, 4) == Action::ToAsync);
        const double t = 100.0 / 1.0301;
        CHECK(feed(s, 4 + 64, t, 0.0, 4) == Action::None);
        CHECK(s.kept());
    }
    {
        AdaptAsyncSelf s(cfg0()); s.arm();
        CHECK(feed(s, 200, 20.0, 5.0, 0) == Action::None);
        CHECK(feed(s, 200, 0.0, 0.0, 3) == Action::None);
        CHECK(s.phase() == Phase::Measure);
    }
    {
        AdaptAsyncSelf s(cfg0()); s.arm();
        CHECK(feed(s, 64, 20.0, 2.0, 2) == Action::ToAsync);
        CHECK(feed(s, 4 + 64, 20.0, 0.1, 3) == Action::None);
        CHECK(s.kept());
    }
    {
        AdaptAsyncSelf s; s.arm();
        CHECK(feed(s, 64, 20.0, 5.0, 3) == Action::None);
        CHECK(s.phase() == Phase::Measure);
        CHECK(feed(s, 63, 20.0, 1.4, 3) == Action::None);
        CHECK(s.window(20.0, 1.4, 3) == Action::ToAsync);
        CHECK(s.wait_fraction() > 0.069 && s.wait_fraction() < 0.071);
    }
    if (g_fail == 0) std::printf("adapt_async_default_test: OK\n");
    return g_fail == 0 ? 0 : 1;
}
