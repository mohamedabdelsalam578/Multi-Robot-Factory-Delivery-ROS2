/* AI-assisted (Assignment 2): scan-to-map ICP matching the Python reference. */
#include "factory_mapping.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

struct FactoryWalls {
    int width, height;
    double resolution, origin_x, origin_y;
    double *xy;
    int *nearest;
};

typedef struct { int dr, dc; double distance2; } Offset;

size_t icp_scan_to_points(const FactoryScan *scan, double laser_x, int step,
    double *out_xy, size_t max_points)
{
    size_t n = 0;
    if (!scan || !scan->ranges || !out_xy || step < 1) return 0;
    for (size_t i = 0; i < scan->size && n < max_points; i++) {
        double r = scan->ranges[i];
        if (i % (size_t)step || !isfinite(r) || !(r > scan->minimum) ||
            !(r < scan->maximum * 0.99)) continue;
        double angle = scan->angle + scan->increment * (double)i;
        out_xy[2*n] = laser_x + r * cos(angle);
        out_xy[2*n+1] = r * sin(angle);
        n++;
    }
    return n;
}

static int offset_order(const void *a, const void *b)
{
    const Offset *x = a, *y = b;
    if (x->distance2 != y->distance2) return x->distance2 < y->distance2 ? -1 : 1;
    if (x->dr != y->dr) return x->dr < y->dr ? -1 : 1;
    return (x->dc > y->dc) - (x->dc < y->dc);
}

FactoryWalls *walls_create(const uint8_t *occupied, int height, int width,
    double resolution, double origin_x, double origin_y, double max_distance)
{
    if (!occupied || height <= 0 || width <= 0 || (size_t)height > 2000000u/(size_t)width ||
        !isfinite(resolution) || resolution <= 0 || !isfinite(origin_x) ||
        !isfinite(origin_y) || !isfinite(max_distance) || max_distance < 0) return NULL;
    size_t count = (size_t)height * (size_t)width, n = 0;
    for (size_t i = 0; i < count; i++) n += occupied[i] != 0;
    if (n < 3) return NULL;
    FactoryWalls *walls = calloc(1, sizeof(*walls));
    if (!walls) return NULL;
    *walls = (FactoryWalls){width, height, resolution, origin_x, origin_y,
        malloc(2*n*sizeof(double)), malloc(count*sizeof(int))};
    int *ids = malloc(count*sizeof(int));
    double reach = ceil(max_distance / resolution);
    /* Offsets outside the map cannot label a cell; clip before converting to int. */
    int rows = (int)fmin(reach, height-1), cols = (int)fmin(reach, width-1);
    size_t capacity = (2*(size_t)rows+1) * (2*(size_t)cols+1);
    Offset *offsets = malloc(capacity*sizeof(*offsets));
    if (!walls->xy || !walls->nearest || !ids || !offsets) {
        free(ids); free(offsets); walls_destroy(walls);
        return NULL;
    }
    n = 0;
    for (size_t i = 0; i < count; i++) {
        ids[i] = walls->nearest[i] = -1;
        if (occupied[i]) {
            walls->xy[2*n] = origin_x + (i % (size_t)width + 0.5) * resolution;
            walls->xy[2*n+1] = origin_y + (i / (size_t)width + 0.5) * resolution;
            ids[i] = (int)n++;
        }
    }
    n = 0;
    for (int dr = -rows; dr <= rows; dr++) {
        for (int dc = -cols; dc <= cols; dc++) {
            double d2 = (double)dr*dr + (double)dc*dc;
            if (d2 <= reach*reach) offsets[n++] = (Offset){dr, dc, d2};
        }
    }
    /* Python's stable distance sort breaks ties by original (dr, dc) order. */
    qsort(offsets, n, sizeof(*offsets), offset_order);
    for (size_t k = 0; k < n; k++) {
        int dr = offsets[k].dr, dc = offsets[k].dc;
        int r0 = dr < 0 ? -dr : 0, r1 = dr > 0 ? height-dr : height;
        int c0 = dc < 0 ? -dc : 0, c1 = dc > 0 ? width-dc : width;
        for (int row = r0; row < r1; row++) {
            for (int col = c0; col < c1; col++) {
                size_t dst = (size_t)row*width + col;
                size_t src = (size_t)(row+dr)*width + (col+dc);
                if (walls->nearest[dst] < 0 && ids[src] >= 0) walls->nearest[dst] = ids[src];
            }
        }
    }
    free(ids); free(offsets);
    return walls;
}

void walls_destroy(FactoryWalls *walls)
{
    if (walls) {
        free(walls->xy);
        free(walls->nearest);
        free(walls);
    }
}

/* Bounds checks precede integer conversion, including for nonfinite scan points. */
static int wall_at(const FactoryWalls *walls, double x, double y)
{
    double col = floor((x-walls->origin_x)/walls->resolution);
    double row = floor((y-walls->origin_y)/walls->resolution);
    if (!(col >= 0 && col < walls->width && row >= 0 && row < walls->height)) return -1;
    return walls->nearest[(size_t)row*walls->width + (size_t)col];
}

static size_t pairs(const FactoryWalls *walls, const double *xy, size_t n,
    const double pose[3], double gate, double *a, double *b, double *sum_sq)
{
    double c = cos(pose[2]), s = sin(pose[2]);
    size_t kept = 0;
    *sum_sq = 0;
    for (size_t i = 0; i < n; i++) {
        double x = xy[2*i]*c - xy[2*i+1]*s + pose[0];
        double y = xy[2*i]*s + xy[2*i+1]*c + pose[1];
        int id = wall_at(walls, x, y);
        if (id < 0) continue;
        double bx = walls->xy[2*(size_t)id], by = walls->xy[2*(size_t)id+1];
        double dx = x-bx, dy = y-by, dist = sqrt(dx*dx + dy*dy);
        if (dist < gate) {
            if (a && b) {
                a[2*kept] = x; a[2*kept+1] = y;
                b[2*kept] = bx; b[2*kept+1] = by;
            }
            *sum_sq += dist*dist;
            kept++;
        }
    }
    return kept;
}

/* Proper 2-D Kabsch rotation: maximize trace(R H), including reflection correction. */
static void best_rigid_transform(const double *a, const double *b, size_t n,
    double *c, double *s, double t[2])
{
    double ac[2] = {0, 0}, bc[2] = {0, 0};
    for (size_t i = 0; i < n; i++) {
        ac[0] += a[2*i]; ac[1] += a[2*i+1];
        bc[0] += b[2*i]; bc[1] += b[2*i+1];
    }
    for (int j = 0; j < 2; j++) { ac[j] /= (double)n; bc[j] /= (double)n; }
    double h00 = 0, h01 = 0, h10 = 0, h11 = 0;
    for (size_t i = 0; i < n; i++) {
        double ax = a[2*i]-ac[0], ay = a[2*i+1]-ac[1];
        double bx = b[2*i]-bc[0], by = b[2*i+1]-bc[1];
        h00 += ax*bx; h01 += ax*by; h10 += ay*bx; h11 += ay*by;
    }
    double angle = atan2(h01-h10, h00+h11);
    *c = cos(angle); *s = sin(angle);
    t[0] = bc[0] - (*c*ac[0] - *s*ac[1]);
    t[1] = bc[1] - (*s*ac[0] + *c*ac[1]);
}

int icp_localize(const double *scan_xy, size_t n_points, const double guess[3],
    const FactoryWalls *walls, int iterations, double max_distance,
    double pose_out[3], double *rms_out, double *matched_out, int *iters_out)
{
    if ((!scan_xy && n_points) || !guess || !walls || !pose_out ||
        n_points > SIZE_MAX/(4*sizeof(double))) return 0;
    double *a = malloc((n_points ? n_points : 1)*4*sizeof(double));
    if (!a) return 0;
    double *b = a + 2*n_points, pose[3] = {guess[0], guess[1], guess[2]};
    double rms = INFINITY, matched = 0, sum_sq;
    int used = 0, too_few = 0;
    while (used < iterations) {
        used++;
        size_t kept = pairs(walls, scan_xy, n_points, pose, max_distance, a, b, &sum_sq);
        matched = n_points ? (double)kept/(double)n_points : 0;
        if (kept < 10) { rms = INFINITY; too_few = 1; break; }
        double c, s, t[2];
        best_rigid_transform(a, b, kept, &c, &s, t);
        double x = c*pose[0] - s*pose[1] + t[0];
        pose[1] = s*pose[0] + c*pose[1] + t[1];
        pose[0] = x;
        double angle = atan2(s, c), yaw = pose[2] + angle;
        pose[2] = atan2(sin(yaw), cos(yaw));
        rms = sqrt(sum_sq/(double)kept);
        if (sqrt(t[0]*t[0] + t[1]*t[1]) < 1e-4 && fabs(angle) < 1e-4) break;
    }
    if (!too_few) {
        size_t kept = pairs(walls, scan_xy, n_points, pose, max_distance, NULL, NULL, &sum_sq);
        matched = n_points ? (double)kept/(double)n_points : NAN;
        if (kept) rms = sqrt(sum_sq/(double)kept);
    }
    memcpy(pose_out, pose, sizeof(pose));
    if (rms_out) *rms_out = rms;
    if (matched_out) *matched_out = matched;
    if (iters_out) *iters_out = used;
    free(a);
    return 1;
}

typedef struct { double pose[3]; size_t near, index; } Candidate;

static int candidate_order(const void *a, const void *b)
{
    const Candidate *x = a, *y = b;
    if (x->near != y->near) return x->near > y->near ? -1 : 1;
    return (x->index > y->index) - (x->index < y->index);
}

/* np.arange uses start + i*((start + step) - start), not repeated addition. */
static int grid_axis(double range, double step, size_t *count, double *stride)
{
    if (!isfinite(range) || !isfinite(step) || step <= 0) return 0;
    double length = ceil(((range+1e-9)-(-range))/step);
    if (!isfinite(length) || length >= (double)SIZE_MAX) return 0;
    *count = length > 0 ? (size_t)length : 0;
    *stride = (-range+step)-(-range);
    return 1;
}

int icp_relocalize(const double *scan_xy, size_t n_points, const double guess[3],
    const FactoryWalls *walls, double xy_range, double xy_step,
    double yaw_range, double yaw_step, int keep,
    double pose_out[3], double *rms_out, double *matched_out, int *iters_out)
{
    size_t nx, nyaw;
    double dx, da;
    if ((!scan_xy && n_points) || !guess || !walls || !pose_out ||
        n_points > SIZE_MAX/(2*sizeof(double)) ||
        !grid_axis(xy_range, xy_step, &nx, &dx) || !grid_axis(yaw_range, yaw_step, &nyaw, &da)) return 0;
    if (nx && (nx > SIZE_MAX/nx || nyaw > SIZE_MAX/nx/nx)) return 0;
    size_t count = nx*nx*nyaw;
    if (count > SIZE_MAX/sizeof(Candidate)) return 0;
    Candidate *candidates = malloc((count ? count : 1)*sizeof(*candidates));
    double *turned = malloc((n_points ? n_points : 1)*2*sizeof(double));
    if (!candidates || !turned) { free(candidates); free(turned); return 0; }
    size_t index = 0;
    for (size_t ia = 0; count && ia < nyaw; ia++) {
        double yaw = guess[2] + (-yaw_range + (double)ia*da), c = cos(yaw), s = sin(yaw);
        for (size_t i = 0; i < n_points; i++) {
            turned[2*i] = scan_xy[2*i]*c - scan_xy[2*i+1]*s;
            turned[2*i+1] = scan_xy[2*i]*s + scan_xy[2*i+1]*c;
        }
        for (size_t ix = 0; ix < nx; ix++) {
            for (size_t iy = 0; iy < nx; iy++) {
                Candidate *candidate = &candidates[index];
                *candidate = (Candidate){{guess[0]+(-xy_range+(double)ix*dx),
                    guess[1]+(-xy_range+(double)iy*dx), yaw}, 0, index};
                double shift[3] = {candidate->pose[0], candidate->pose[1], 0}, unused;
                candidate->near = pairs(walls, turned, n_points, shift, 0.15, NULL, NULL, &unused);
                index++;
            }
        }
    }
    qsort(candidates, count, sizeof(*candidates), candidate_order);
    /* Python candidates[:keep], including zero and negative slice bounds. */
    size_t use = keep >= 0 ? ((size_t)keep < count ? (size_t)keep : count) :
        ((uint64_t)(-(int64_t)keep) < count ? count-(size_t)(-(int64_t)keep) : 0);
    memcpy(pose_out, guess, 3*sizeof(double));
    double best_rms = INFINITY, best_matched = 0;
    int best_iters = 0, ok = 1;
    for (size_t k = 0; k < use; k++) {
        double pose[3], rms, matched;
        int used;
        if (!icp_localize(scan_xy, n_points, candidates[k].pose, walls, 20, 0.3,
                pose, &rms, &matched, &used)) { ok = 0; break; }
        if (matched > best_matched || (matched == best_matched && -rms > -best_rms)) {
            memcpy(pose_out, pose, 3*sizeof(double));
            best_rms = rms; best_matched = matched; best_iters = used;
        }
    }
    if (rms_out) *rms_out = best_rms;
    if (matched_out) *matched_out = best_matched;
    if (iters_out) *iters_out = best_iters;
    free(candidates); free(turned);
    return ok;
}
