// Offline branch-and-bound for axis-aligned occupancy grids. No ROS
// dependencies. A box is discarded only if no free origin exists, all poses are
// in the reference tolerance, or its upper score bound falls below the margin.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
using namespace std;

namespace {
struct Point {
  double x, y;
};
struct Box {
  double x, y, a, hx, hy, ha;
};
struct Field {
  int w, h, side;
  double res, eps;
  const float *const *peak;
  const int64_t *integral; // padded, bottom-up
  struct Rect {
    int l, r, b, t;
  };
  Rect bounds(double x, double y, double dx, double dy) const {
    return {max(0, int(floor((x - dx - eps) / res))),
            min(w - 1, int(floor((x + dx + eps) / res))),
            max(0, int(floor((y - dy - eps) / res))),
            min(h - 1, int(floor((y + dy + eps) / res)))};
  }
  bool free_cell(Rect r) const {
    if (r.l > r.r || r.b > r.t)
      return false;
    auto at = [&](int i, int j) { return integral[i * (w + 1) + j]; };
    return at(r.t + 1, r.r + 1) - at(r.b, r.r + 1) - at(r.t + 1, r.l) +
               at(r.b, r.l) >
           0;
  }
  double maximum(Rect r) const {
    if (r.l > r.r || r.b > r.t)
      return 0;
    int level = 31 - __builtin_clz(unsigned(max(r.r - r.l, r.t - r.b) + 1));
    int edge = 1 << level, n = side - edge + 1;
    // Four overlapping squares cover the rectangle, possibly with extra cells.
    int x1 = min(r.l, n - 1), x2 = max(0, r.r - edge + 1);
    int y1 = min(h - 1 - r.t, n - 1), y2 = max(0, h - r.b - edge);
    const auto *p = peak[level];
    return max(
        {p[y1 * n + x1], p[y1 * n + x2], p[y2 * n + x1], p[y2 * n + x2]});
  }
};

// A table entry stores an upper endpoint likelihood (low seven bits, rounded
// up) and whether any cell in the square is free (high bit). Plane zero is
// all ones: unrepresentable offsets must not exclude a possible pose.
struct WindowGrid {
  const uint8_t *data;
  const int32_t *spans;
  int planes, pad, stride, rows;
  const Field &field;

  int offset(Point p, int width, double c, double s, double dc,
             double ds) const {
    const double u = c * p.x - s * p.y, v = s * p.x + c * p.y;
    // Rotation by delta moves u by u*(cos(delta)-1) - v*sin(delta).
    // Bound each axis independently for every delta in [-half, half].
    const double dx = abs(u) * dc + abs(v) * ds + 2 * field.eps;
    const double dy = abs(v) * dc + abs(u) * ds + 2 * field.eps;
    int x = int(floor((u - dx) / field.res)),
        y = int(floor((v - dy) / field.res));
    int nx = int(floor((u + dx) / field.res)) - x;
    int ny = int(floor((v + dy) / field.res)) - y;
    // The origin translates continuously over 'width' grid cells.
    // Include both ends even when the upper end lies on a grid line.
    int edge = width + 1 + max(nx, ny);
    int k = lower_bound(spans, spans + planes, edge) - spans;
    if (k == planes || abs(x) >= pad || abs(y) >= pad)
      return 0;
    return ((k + 1) * rows + y + pad) * stride + x + pad;
  }
};

struct Cell {
  int x, y;
};
struct Ray {
  int hit;
  array<int, 5> interior;
};

struct GridSearch {
  const WindowGrid &grid;
  const Point *points;
  double yaw;
  int n, limit, loss_limit;
  int &count;
  vector<Box> &survivors;

  bool possible_origin(int x, int y, int width) const {
    const Field &f = grid.field;
    // One extra cell covers float conversion at either boundary.
    return x < f.w && y < f.h &&
           f.free_cell({max(0, x - 1), min(f.w - 1, x + width), max(0, y - 1),
                        min(f.h - 1, y + width)});
  }

  bool sweep(const vector<Cell> &cells, int width, double angle, double half) {
    if (cells.empty())
      return true;
    const double c = cos(yaw + angle), s = sin(yaw + angle), dc = 1 - cos(half),
                 ds = sin(half);
    vector<Ray> rays(n);
    for (int i = 0; i < n; i++) {
      rays[i].hit = grid.offset(points[i], width, c, s, dc, ds);
      for (int j = 0; j < 5; j++)
        rays[i].interior[j] =
            grid.offset(points[(j + 1) * n + i], width, c, s, dc, ds);
    }
    const Field &f = grid.field;
    vector<Cell> children;
    for (auto [x, y] : cells) {
      if (count >= limit)
        return false;
      ++count;
      const auto *base = grid.data + y * grid.stride + x;
      int remaining = loss_limit;
      for (const Ray &ray : rays) {
        const auto &q = ray.interior;
        int mask =
            base[q[0]] & base[q[1]] & base[q[2]] & base[q[3]] & base[q[4]];
        // Each of the five samples must have at least one possible
        // free cell. They need not attain those maxima together.
        int upper = (mask & 128) ? (base[ray.hit] & 127) : 0;
        remaining -= 127 - upper;
        if (remaining < 0)
          break;
      }
      if (remaining < 0)
        continue;
      if (width == 3) {
        double r = width * f.res / 2;
        survivors.push_back(
            {x * f.res + r, y * f.res + r, angle, r + f.eps, r + f.eps, half});
      } else {
        for (int i : {x, x + width / 2})
          for (int j : {y, y + width / 2})
            if (possible_origin(i, j, width / 2))
              children.push_back({i, j});
      }
    }
    if (children.empty())
      return true;
    return sweep(children, width / 2, angle - half / 2, half / 2) &&
           sweep(children, width / 2, angle + half / 2, half / 2);
  }

  bool run() {
    // Initial 12-cell tiles, then 6 and 3. Every split covers all four
    // quadrants and both half angles. This is a continuous cover.
    vector<Cell> cells;
    for (int y = 0; y < grid.field.h; y += 12)
      for (int x = 0; x < grid.field.w; x += 12)
        if (possible_origin(x, y, 12))
          cells.push_back({x, y});
    constexpr int bins = 72;
    const double half = acos(-1.) / bins;
    for (int i = 0; i < bins; i++)
      if (!sweep(cells, 12, (2 * i + 1 - bins) * half, half))
        return false;
    return true;
  }
};

} // namespace

// Return 1 for exhaustive exclusion, 0 for unresolved and -1 for a possible
// witness. The caller must rescore a witness in the original Python matcher.
extern "C" int exclude_v2(int w, int h, int side, double res, double x0,
                          double y0, const float *const *peak,
                          const int64_t *integral, const Point *points, int n,
                          const double *pose, double threshold, int limit,
                          double *result, const uint8_t *data,
                          const int32_t *spans, int num_spans, int pad) {
  const double pi = acos(-1.);
  // Caller restricts world coordinates to +/- 1000m, resolution >= 1cm,
  // range <= 100m. Inflate for float32 world_to_grid and scalar promotion.
  double eps = 2e-6 * (abs(x0) + abs(y0) + (w + h) * res + 200);
  Field field{w, h, side, res, eps, peak, integral};
  double xref = pose[0] - x0, yref = pose[1] - y0;
  vector<Box> stack = {
      {w * res / 2, h * res / 2, 0, w * res / 2 + eps, h * res / 2 + eps, pi}};
  // Median beam length balances yaw and translation subdivisions. A single
  // long return must not force fine angular splits of distant empty areas.
  vector<double> radii;
  for (int i = 0; i < n; i++)
    radii.push_back(hypot(points[i].x, points[i].y));
  nth_element(radii.begin(), radii.begin() + n / 2, radii.end());
  double radius = max(.1, radii[n / 2]);
  int count = 0;
  if (data) {
    // Keep the original floating-point search for surviving boxes.
    // Both stages consume a single evaluation budget.
    if (eps >= res || !spans || num_spans < 1 || pad < 1 || n > 1000000)
      return 0;
    WindowGrid grid{data,        spans,       num_spans, pad,
                    w + 2 * pad, h + 2 * pad, field};
    int allowed = int(ceil((1 - threshold + 1e-6) * n * 127));
    stack.clear();
    GridSearch scan{grid, points, pose[2], n, limit, allowed, count, stack};
    if (!scan.run()) {
      result[0] = count;
      return 0;
    }
  }
  while (!stack.empty()) {
    result[0] = count;
    if (count >= limit)
      return 0;
    ++count;
    auto b = stack.back();
    stack.pop_back();
    if (!field.free_cell(field.bounds(b.x, b.y, b.hx, b.hy)))
      continue;
    double dist = hypot(b.x - xref, b.y - yref);
    if (dist + hypot(b.hx, b.hy) <= .40 && abs(b.a) + b.ha <= pi / 15)
      continue;
    double c = cos(pose[2] + b.a), s = sin(pose[2] + b.a);
    double dc = 1 - cos(b.ha), ds = sin(min(pi / 2, b.ha));
    auto rect = [&](Point p) {
      double u = c * p.x - s * p.y, v = s * p.x + c * p.y;
      return field.bounds(b.x + u, b.y + v, b.hx + abs(u) * dc + abs(v) * ds,
                          b.hy + abs(v) * dc + abs(u) * ds);
    };
    double remaining = (1 - threshold + 1e-6) * n;
    for (int i = 0; i < n && remaining >= 0; i++) {
      double value = field.maximum(rect(points[i]));
      // Dropping interior constraints for coarse boxes only widens the bound.
      if (value > 0 && max(b.hx, b.hy) < .3) {
        for (int j = 5; j >= 1; j--) {
          if (!field.free_cell(rect(points[j * n + i]))) {
            value = 0;
            break;
          }
        }
      }
      remaining -= 1 - value;
    }
    if (remaining < 0)
      continue;
    if (max(b.hx, b.hy) < res / 64 && b.ha < pi / 18000) {
      result[0] = count;
      result[1] = b.x + x0;
      result[2] = b.y + y0;
      result[3] = pose[2] + b.a;
      return -1;
    }
    // Bisect a pose dimension without dropping either half.
    double rot = radius * 2 * sin(b.ha / 2);
    if (max(b.hx, b.hy) >= rot) {
      if (b.hx >= b.hy) {
        b.hx /= 2;
        b.x -= b.hx;
        stack.push_back(b);
        b.x += 2 * b.hx;
      } else {
        b.hy /= 2;
        b.y -= b.hy;
        stack.push_back(b);
        b.y += 2 * b.hy;
      }
    } else {
      b.ha /= 2;
      b.a -= b.ha;
      stack.push_back(b);
      b.a += 2 * b.ha;
    }
    stack.push_back(b);
  }
  result[0] = count;
  return 1;
}
