#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <sys/time.h>
#include <vector>

#include <pthread.h>

struct Neighbor {
  int index;
  double dist2;
};

struct KnnResult {
  std::vector<std::vector<Neighbor>> neighbors;
};

struct KnnContext {
  const std::vector<double> *points;
  int n;
  int d;
  int k;
  int leaf_size;
  int merge_window;
  std::vector<int> *ids;
  KnnResult *result;
  std::atomic<unsigned long long> distance_evaluations;
};

struct NodeTask {
  KnnContext *ctx;
  int begin;
  int end;
  int depth;
  int threads;
};

static void usage(const char *program);
static long long parse_long_long(const char *text, const char *name);
static double elapsed_ms(const timeval &start, const timeval &end);
static double squared_distance(const KnnContext &ctx, int a, int b);
static void add_neighbor(std::vector<Neighbor> &list, int candidate,
                         double dist2, int k);
static int choose_split_dimension(const KnnContext &ctx, int begin, int end);
static void compute_leaf(KnnContext &ctx, int begin, int end);
static void merge_children(KnnContext &ctx, const std::vector<int> &left,
                           const std::vector<int> &right);
static void solve_node(KnnContext &ctx, int begin, int end, int depth,
                       int threads);
static void *node_thread(void *arg);
static KnnResult knn_pthreads(const std::vector<double> &points, int n, int d,
                              int k, int max_threads, int leaf_size,
                              int merge_window,
                              unsigned long long *distance_evaluations);
static KnnResult knn_exact_serial(const std::vector<double> &points, int n,
                                  int d, int k,
                                  unsigned long long *distance_evaluations);
static double recall_at_k(const KnnResult &approx, const KnnResult &exact,
                          int k);
static long double checksum(const KnnResult &result);
static std::vector<double> generate_points(int n, int d, unsigned int seed);
static bool read_points(const std::string &path, std::vector<double> *points,
                        int *n, int *d);
static void sort_result(KnnResult *result);

int main(int argc, char **argv)
{
  int n = 2000;
  int d = 8;
  int k = 5;
  int threads = 4;
  int leaf_size = 64;
  int merge_window = 32;
  unsigned int seed = 1;
  std::vector<double> points;
  bool file_mode = false;
  std::string input_path;

  if (argc >= 2 && std::strcmp(argv[1], "--help") == 0) {
    usage(argv[0]);
    return EXIT_SUCCESS;
  }

  if (argc >= 2 && std::strcmp(argv[1], "--file") == 0) {
    file_mode = true;
    if (argc < 6 || argc > 7) {
      usage(argv[0]);
      return EXIT_FAILURE;
    }
    input_path = argv[2];
    k = static_cast<int>(parse_long_long(argv[3], "k"));
    threads = static_cast<int>(parse_long_long(argv[4], "threads"));
    leaf_size = static_cast<int>(parse_long_long(argv[5], "leaf_size"));
    if (argc == 7) {
      merge_window = static_cast<int>(parse_long_long(argv[6], "merge_window"));
    }
  } else {
    if (argc > 8) {
      usage(argv[0]);
      return EXIT_FAILURE;
    }
    if (argc >= 2) {
      n = static_cast<int>(parse_long_long(argv[1], "n"));
    }
    if (argc >= 3) {
      d = static_cast<int>(parse_long_long(argv[2], "d"));
    }
    if (argc >= 4) {
      k = static_cast<int>(parse_long_long(argv[3], "k"));
    }
    if (argc >= 5) {
      threads = static_cast<int>(parse_long_long(argv[4], "threads"));
    }
    if (argc >= 6) {
      leaf_size = static_cast<int>(parse_long_long(argv[5], "leaf_size"));
    }
    if (argc >= 7) {
      merge_window = static_cast<int>(parse_long_long(argv[6], "merge_window"));
    }
    if (argc >= 8) {
      seed = static_cast<unsigned int>(parse_long_long(argv[7], "seed"));
    }
  }

  if (file_mode) {
    if (!read_points(input_path, &points, &n, &d)) {
      return EXIT_FAILURE;
    }
  } else {
    points = generate_points(n, d, seed);
  }

  if (n < 2 || d < 1 || k < 1 || threads < 1 || leaf_size < 2 ||
      merge_window < 0) {
    std::cerr << "invalid parameters\n";
    usage(argv[0]);
    return EXIT_FAILURE;
  }

  if (k >= n) {
    k = n - 1;
  }

  timeval start{};
  timeval end{};
  unsigned long long approx_evaluations = 0;

  gettimeofday(&start, nullptr);
  KnnResult approx = knn_pthreads(points, n, d, k, threads, leaf_size,
                                  merge_window, &approx_evaluations);
  gettimeofday(&end, nullptr);
  const double pthread_ms = elapsed_ms(start, end);

  std::cout << std::fixed << std::setprecision(3);
  std::cout << "mode=" << (merge_window == 0 ? "exact-recursive" : "approx")
            << "\n";
  std::cout << "n=" << n << "\n";
  std::cout << "d=" << d << "\n";
  std::cout << "k=" << k << "\n";
  std::cout << "threads=" << threads << "\n";
  std::cout << "leaf_size=" << leaf_size << "\n";
  std::cout << "merge_window=" << merge_window << "\n";
  std::cout << "pthread_time_ms=" << pthread_ms << "\n";
  std::cout << "pthread_distance_evaluations=" << approx_evaluations << "\n";
  std::cout << "pthread_checksum=" << checksum(approx) << "\n";

  if (n <= 6000) {
    unsigned long long exact_evaluations = 0;

    gettimeofday(&start, nullptr);
    KnnResult exact = knn_exact_serial(points, n, d, k, &exact_evaluations);
    gettimeofday(&end, nullptr);

    std::cout << "exact_time_ms=" << elapsed_ms(start, end) << "\n";
    std::cout << "exact_distance_evaluations=" << exact_evaluations << "\n";
    std::cout << "recall_at_k=" << recall_at_k(approx, exact, k) << "\n";
  } else {
    std::cout << "recall_at_k=skipped_n_gt_6000\n";
  }

  std::cout << "first_point_neighbors=";
  for (int i = 0; i < static_cast<int>(approx.neighbors[0].size()); i++) {
    if (i != 0) {
      std::cout << ",";
    }
    std::cout << approx.neighbors[0][i].index << ":"
              << std::sqrt(approx.neighbors[0][i].dist2);
  }
  std::cout << "\n";

  return EXIT_SUCCESS;
}

static void usage(const char *program)
{
  std::cerr
      << "usage:\n"
      << "  " << program
      << " [n d k threads leaf_size merge_window seed]\n"
      << "  " << program
      << " --file points.txt k threads leaf_size [merge_window]\n\n"
      << "merge_window=0 compares all cross-subtree pairs, which makes the\n"
      << "recursive solution exact. merge_window>0 compares only the selected\n"
      << "boundary candidates at each merge and gives the approximate version.\n"
      << "Input file format: first two values are n and d, followed by n*d\n"
      << "floating-point coordinates.\n";
}

static long long parse_long_long(const char *text, const char *name)
{
  char *end = nullptr;
  errno = 0;
  const long long value = std::strtoll(text, &end, 10);

  if (errno != 0 || end == text || *end != '\0' || value < 0 ||
      value > std::numeric_limits<int>::max()) {
    std::cerr << name << " must be a non-negative integer: " << text << "\n";
    std::exit(EXIT_FAILURE);
  }

  return value;
}

static double elapsed_ms(const timeval &start, const timeval &end)
{
  const double sec = static_cast<double>(end.tv_sec - start.tv_sec) * 1000.0;
  const double usec = static_cast<double>(end.tv_usec - start.tv_usec) / 1000.0;

  return sec + usec;
}

static double squared_distance(const KnnContext &ctx, int a, int b)
{
  const std::vector<double> &points = *ctx.points;
  double sum = 0.0;

  for (int dim = 0; dim < ctx.d; dim++) {
    const double diff = points[a * ctx.d + dim] - points[b * ctx.d + dim];
    sum += diff * diff;
  }

  return sum;
}

static void add_neighbor(std::vector<Neighbor> &list, int candidate,
                         double dist2, int k)
{
  for (Neighbor &neighbor : list) {
    if (neighbor.index == candidate) {
      if (dist2 < neighbor.dist2) {
        neighbor.dist2 = dist2;
      }
      return;
    }
  }

  if (static_cast<int>(list.size()) < k) {
    list.push_back({candidate, dist2});
    return;
  }

  int worst = 0;
  for (int i = 1; i < k; i++) {
    if (list[i].dist2 > list[worst].dist2) {
      worst = i;
    }
  }

  if (dist2 < list[worst].dist2) {
    list[worst] = {candidate, dist2};
  }
}

static int choose_split_dimension(const KnnContext &ctx, int begin, int end)
{
  const std::vector<double> &points = *ctx.points;
  const std::vector<int> &ids = *ctx.ids;
  int best_dim = 0;
  double best_variance = -1.0;
  const int count = end - begin;

  for (int dim = 0; dim < ctx.d; dim++) {
    double mean = 0.0;
    double variance = 0.0;

    for (int i = begin; i < end; i++) {
      mean += points[ids[i] * ctx.d + dim];
    }
    mean /= static_cast<double>(count);

    for (int i = begin; i < end; i++) {
      const double delta = points[ids[i] * ctx.d + dim] - mean;
      variance += delta * delta;
    }

    if (variance > best_variance) {
      best_variance = variance;
      best_dim = dim;
    }
  }

  return best_dim;
}

static void compute_leaf(KnnContext &ctx, int begin, int end)
{
  std::vector<int> &ids = *ctx.ids;
  unsigned long long local_evaluations = 0;

  for (int i = begin; i < end; i++) {
    for (int j = i + 1; j < end; j++) {
      const int a = ids[i];
      const int b = ids[j];
      const double dist2 = squared_distance(ctx, a, b);

      local_evaluations++;
      add_neighbor(ctx.result->neighbors[a], b, dist2, ctx.k);
      add_neighbor(ctx.result->neighbors[b], a, dist2, ctx.k);
    }
  }

  ctx.distance_evaluations.fetch_add(local_evaluations,
                                     std::memory_order_relaxed);
}

static void merge_children(KnnContext &ctx, const std::vector<int> &left,
                           const std::vector<int> &right)
{
  unsigned long long local_evaluations = 0;

  for (int a : left) {
    for (int b : right) {
      const double dist2 = squared_distance(ctx, a, b);

      local_evaluations++;
      add_neighbor(ctx.result->neighbors[a], b, dist2, ctx.k);
      add_neighbor(ctx.result->neighbors[b], a, dist2, ctx.k);
    }
  }

  ctx.distance_evaluations.fetch_add(local_evaluations,
                                     std::memory_order_relaxed);
}

static void solve_node(KnnContext &ctx, int begin, int end, int depth,
                       int threads)
{
  const int count = end - begin;
  std::vector<int> &ids = *ctx.ids;

  if (count <= ctx.leaf_size) {
    compute_leaf(ctx, begin, end);
    return;
  }

  const int split_dim = choose_split_dimension(ctx, begin, end);
  const int mid = begin + count / 2;

  std::sort(ids.begin() + begin, ids.begin() + end,
            [&](int a, int b) {
              const std::vector<double> &points = *ctx.points;
              const double av = points[a * ctx.d + split_dim];
              const double bv = points[b * ctx.d + split_dim];
              if (av == bv) {
                return a < b;
              }
              return av < bv;
            });

  int left_window = mid - begin;
  int right_window = end - mid;
  if (ctx.merge_window > 0) {
    left_window = std::min(left_window, ctx.merge_window);
    right_window = std::min(right_window, ctx.merge_window);
  }

  const std::vector<int> left_candidates(ids.begin() + mid - left_window,
                                         ids.begin() + mid);
  const std::vector<int> right_candidates(ids.begin() + mid,
                                          ids.begin() + mid + right_window);

  if (threads > 1) {
    pthread_t child{};
    NodeTask *left_task = new NodeTask{
        &ctx,
        begin,
        mid,
        depth + 1,
        threads / 2,
    };
    const int right_threads = threads - threads / 2;
    const int error = pthread_create(&child, nullptr, node_thread, left_task);

    if (error == 0) {
      solve_node(ctx, mid, end, depth + 1, right_threads);
      const int join_error = pthread_join(child, nullptr);
      if (join_error != 0) {
        std::cerr << "pthread_join failed: " << std::strerror(join_error)
                  << "\n";
        std::exit(EXIT_FAILURE);
      }
    } else {
      std::cerr << "pthread_create failed, falling back to serial node: "
                << std::strerror(error) << "\n";
      delete left_task;
      solve_node(ctx, begin, mid, depth + 1, 1);
      solve_node(ctx, mid, end, depth + 1, 1);
    }
  } else {
    solve_node(ctx, begin, mid, depth + 1, 1);
    solve_node(ctx, mid, end, depth + 1, 1);
  }

  merge_children(ctx, left_candidates, right_candidates);
}

static void *node_thread(void *arg)
{
  NodeTask *task = static_cast<NodeTask *>(arg);

  solve_node(*task->ctx, task->begin, task->end, task->depth, task->threads);
  delete task;

  return nullptr;
}

static KnnResult knn_pthreads(const std::vector<double> &points, int n, int d,
                              int k, int max_threads, int leaf_size,
                              int merge_window,
                              unsigned long long *distance_evaluations)
{
  std::vector<int> ids(static_cast<size_t>(n));
  KnnResult result;
  KnnContext ctx{};

  std::iota(ids.begin(), ids.end(), 0);
  result.neighbors.resize(static_cast<size_t>(n));
  for (std::vector<Neighbor> &list : result.neighbors) {
    list.reserve(static_cast<size_t>(k));
  }

  ctx.points = &points;
  ctx.n = n;
  ctx.d = d;
  ctx.k = k;
  ctx.leaf_size = leaf_size;
  ctx.merge_window = merge_window;
  ctx.ids = &ids;
  ctx.result = &result;
  ctx.distance_evaluations = 0;

  solve_node(ctx, 0, n, 0, max_threads);
  sort_result(&result);

  if (distance_evaluations != nullptr) {
    *distance_evaluations = ctx.distance_evaluations.load();
  }

  return result;
}

static KnnResult knn_exact_serial(const std::vector<double> &points, int n,
                                  int d, int k,
                                  unsigned long long *distance_evaluations)
{
  KnnResult result;
  KnnContext ctx{};
  std::vector<int> ids(static_cast<size_t>(n));

  std::iota(ids.begin(), ids.end(), 0);
  result.neighbors.resize(static_cast<size_t>(n));
  for (std::vector<Neighbor> &list : result.neighbors) {
    list.reserve(static_cast<size_t>(k));
  }

  ctx.points = &points;
  ctx.n = n;
  ctx.d = d;
  ctx.k = k;
  ctx.leaf_size = n;
  ctx.merge_window = 0;
  ctx.ids = &ids;
  ctx.result = &result;
  ctx.distance_evaluations = 0;

  compute_leaf(ctx, 0, n);
  sort_result(&result);

  if (distance_evaluations != nullptr) {
    *distance_evaluations = ctx.distance_evaluations.load();
  }

  return result;
}

static double recall_at_k(const KnnResult &approx, const KnnResult &exact,
                          int k)
{
  long long found = 0;
  long long total = 0;

  for (size_t i = 0; i < exact.neighbors.size(); i++) {
    for (int e = 0; e < k && e < static_cast<int>(exact.neighbors[i].size());
         e++) {
      const int exact_index = exact.neighbors[i][e].index;
      total++;

      for (int a = 0;
           a < k && a < static_cast<int>(approx.neighbors[i].size()); a++) {
        if (approx.neighbors[i][a].index == exact_index) {
          found++;
          break;
        }
      }
    }
  }

  if (total == 0) {
    return 0.0;
  }

  return static_cast<double>(found) / static_cast<double>(total);
}

static long double checksum(const KnnResult &result)
{
  long double sum = 0.0L;

  for (const std::vector<Neighbor> &list : result.neighbors) {
    for (const Neighbor &neighbor : list) {
      sum += static_cast<long double>(neighbor.index + 1) *
             (1.0L + static_cast<long double>(neighbor.dist2));
    }
  }

  return sum;
}

static std::vector<double> generate_points(int n, int d, unsigned int seed)
{
  std::mt19937 generator(seed);
  std::normal_distribution<double> cluster_offset(0.0, 5.0);
  std::normal_distribution<double> local_noise(0.0, 0.25);
  const int clusters = 8;
  std::vector<double> centers(static_cast<size_t>(clusters * d));
  std::vector<double> points(static_cast<size_t>(n * d));

  for (double &value : centers) {
    value = cluster_offset(generator);
  }

  for (int i = 0; i < n; i++) {
    const int cluster = i % clusters;
    for (int dim = 0; dim < d; dim++) {
      points[i * d + dim] =
          centers[cluster * d + dim] + local_noise(generator);
    }
  }

  return points;
}

static bool read_points(const std::string &path, std::vector<double> *points,
                        int *n, int *d)
{
  std::ifstream input(path);

  if (!input) {
    std::cerr << "cannot open input file: " << path << "\n";
    return false;
  }

  input >> *n >> *d;
  if (!input || *n < 2 || *d < 1) {
    std::cerr << "invalid input header; expected: n d\n";
    return false;
  }

  points->assign(static_cast<size_t>(*n * *d), 0.0);
  for (double &value : *points) {
    input >> value;
    if (!input) {
      std::cerr << "not enough coordinate values in input file\n";
      return false;
    }
  }

  return true;
}

static void sort_result(KnnResult *result)
{
  for (std::vector<Neighbor> &list : result->neighbors) {
    std::sort(list.begin(), list.end(), [](const Neighbor &a,
                                           const Neighbor &b) {
      if (a.dist2 == b.dist2) {
        return a.index < b.index;
      }
      return a.dist2 < b.dist2;
    });
  }
}
