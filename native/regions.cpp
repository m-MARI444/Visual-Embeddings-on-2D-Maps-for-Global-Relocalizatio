// Generate scan proposals around a visual shortlist. Never certifies
// uniqueness.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
struct Pose {
  int x, y;
  double a;
  int score;
};
struct Endpoint {
  int x, y;
};
struct Search {
  const unsigned char *free, *maps;
  int w, h;
  const double *points;
  int n;
  double lx, ly;
  double resolution;

  // Use the same five free-space probes as the Python matcher at subcell
  // precision. Python recomputes the actual continuous score of each winner.
  void fine(Pose p, double *xyz) const {
    const auto field = maps + 2 * w * h;
    int best = -1;
    for (int k = -1; k <= 1; ++k) {
      const double a = p.a + k * std::acos(-1.) / 720;
      double c = std::cos(a) / resolution, s = std::sin(a) / resolution;
      double ox = c * lx - s * ly, oy = s * lx + c * ly;
      for (double dx : {-.49, 0., .49})
        for (double dy : {-.49, 0., .49}) {
          double x = p.x + .5 + dx, y = p.y + .5 + dy;
          int value = 0;
          for (int i = 0; i < n; i += 2) {
            double u = c * points[2 * i] - s * points[2 * i + 1];
            double v = s * points[2 * i] + c * points[2 * i + 1];
            int col = int(std::floor(x + u)), row = int(std::floor(y + v));
            if (unsigned(col) >= unsigned(w) || unsigned(row) >= unsigned(h))
              continue;
            int score = field[row * w + col];
            if (!score)
              continue;
            for (double t : {.1, .3, .5, .7, .9}) {
              int xx = int(std::floor(x + ox + t * (u - ox))),
                  yy = int(std::floor(y + oy + t * (v - oy)));
              if (unsigned(xx) >= unsigned(w) || unsigned(yy) >= unsigned(h) ||
                  !free[yy * w + xx]) {
                score = 0;
                break;
              }
            }
            value += score;
          }
          if (value > best) {
            best = value;
            xyz[0] = p.x + dx;
            xyz[1] = p.y + dy;
            xyz[2] = a;
          }
        }
    }
  }

  void sample(int cx, int cy, int radius, int step, double yaw, int half,
              int level, int stride, std::vector<Pose> &out) const {
    const auto field = maps + level * w * h;
    std::vector<Endpoint> offsets;
    for (int k = -half; k <= half; ++k) {
      double a = yaw + k * std::array<double, 3>{5., 1., .25}[level] *
                           std::acos(-1.) / 180;
      double c = std::cos(a) / resolution, s = std::sin(a) / resolution;
      offsets.clear();
      for (int i = 0; i < n; i += stride) {
        double x = points[2 * i], y = points[2 * i + 1];
        offsets.push_back(
            {int(std::round(c * x - s * y)), int(std::round(s * x + c * y))});
      }
      for (int y = cy - radius; y <= cy + radius; y += step)
        for (int x = cx - radius; x <= cx + radius; x += step) {
          if (x < 0 || x >= w || y < 0 || y >= h || !free[y * w + x])
            continue;
          int score = 0;
          for (auto p : offsets) {
            int u = x + p.x, v = y + p.y;
            if (unsigned(u) < unsigned(w) && unsigned(v) < unsigned(h))
              score += field[v * w + u];
          }
          out.push_back({x, y, a, score});
        }
    }
  }
};
} // namespace

// The caller supplies an axis-aligned bottom-up grid. Only endpoint scores
// order search seeds. Python rescores each finalist using the full scan model.
extern "C" int region_seeds_v2(const unsigned char *free,
                               const unsigned char *maps, int w, int h,
                               const double *points, int n, double resolution,
                               int x, int y, double lx, double ly,
                               double *output) {
  if (!free || !maps || !points || !output || n < 10 || n > 10000 || w <= 0 ||
      h <= 0 || w > 4096 || h > 4096 || resolution < .04 || resolution > .06)
    return 0;
  Search search{free, maps, w, h, points, n, lx, ly, resolution};
  std::vector<Pose> poses, chosen;
  search.sample(x, y, 40, 5, 0, 36, 0, std::max(1, n / 80), poses);
  auto less = [](const Pose &a, const Pose &b) { return a.score < b.score; };
  for (int j = 0; j < 3; ++j) {
    if (poses.empty())
      break;
    Pose p = *std::max_element(poses.begin(), poses.end(), less);
    if (!p.score)
      break;
    chosen.push_back(p);
    for (auto &q : poses)
      if (std::hypot(p.x - q.x, p.y - q.y) * resolution <= .55 &&
          std::cos(p.a - q.a) > .965)
        q.score = 0;
  }
  int count = 0;
  for (auto p : chosen) {
    for (int level : {1, 2}) {
      poses.clear();
      search.sample(p.x, p.y, level == 1 ? 5 : 2, 1, p.a, level == 1 ? 4 : 5,
                    level, std::max(1, n / (level == 1 ? 130 : 300)), poses);
      if (!poses.empty())
        p = *std::max_element(poses.begin(), poses.end(), less);
    }
    search.fine(p, output + 3 * count);
    count++;
  }
  return count;
}
