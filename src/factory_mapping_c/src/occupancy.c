#include "factory_mapping.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

FactoryGrid *grid_create(int width, int height, double res, double x, double y,
    double max_range, double sensor_offset, float occupied, float free, float low, float high)
{
    if (width <= 0 || height <= 0 || (size_t)width * height > 2000000 ||
        !isfinite(res) || res <= 0.0 || !isfinite(x) || !isfinite(y) ||
        !isfinite(max_range) || max_range <= 0.0 || !isfinite(sensor_offset) ||
        !isfinite(occupied) || !isfinite(free) || !isfinite(low) || !isfinite(high) ||
        low > high) {
        return NULL;
    }

    FactoryGrid *grid = malloc(sizeof(*grid));
    if (!grid) {
        return NULL;
    }
    size_t count = (size_t)width * height;
    *grid = (FactoryGrid){
        width, height, res, x, y, max_range, sensor_offset, occupied, free, low, high,
        calloc(count, sizeof(float)), calloc(count, 1), calloc(count, 1)
    };
    if (!grid->odds || !grid->seen || !grid->evidence) {
        grid_destroy(grid);
        return NULL;
    }
    return grid;
}

void grid_destroy(FactoryGrid *grid)
{
    if (grid) {
        free(grid->odds);
        free(grid->seen);
        free(grid->evidence);
        free(grid);
    }
}

static void mark(FactoryGrid *grid, double x, double y, uint8_t evidence)
{
    double col = (x - grid->origin_x) / grid->resolution;
    double row = (y - grid->origin_y) / grid->resolution;
    if (col >= 0 && col < grid->width && row >= 0 && row < grid->height) {
        size_t i = (size_t)row * grid->width + (size_t)col;
        if (grid->evidence[i] < evidence) {
            grid->evidence[i] = evidence;
        }
    }
}

void grid_scan(FactoryGrid *grid, const double pose[3], const FactoryScan *scan)
{
    double limit = fmin(scan->maximum, grid->max_range);
    if (!(limit > scan->minimum && scan->minimum >= 0)) {
        return;
    }
    size_t count = (size_t)grid->width * grid->height;
    memset(grid->evidence, 0, count);
    double x = pose[0] + grid->sensor_offset * cos(pose[2]);
    double y = pose[1] + grid->sensor_offset * sin(pose[2]);
    double stride = grid->resolution / 2;
    for (size_t beam = 0; beam < scan->size; beam++) {
        double range = scan->ranges[beam];
        if (!(range > scan->minimum)) {
            continue;
        }
        double angle = pose[2] + scan->angle + scan->increment * beam;
        double c = cos(angle), s = sin(angle);
        int hit = range < limit;
        double end = hit ? range - grid->resolution : limit;
        for (size_t step = 0; step * stride < end; step++) {
            double distance = step * stride;
            mark(grid, x + distance * c, y + distance * s, 1);
        }
        if (hit) {
            mark(grid, x + range * c, y + range * s, 2);
        }
    }
    for (size_t i = 0; i < count; i++) {
        if (grid->evidence[i]) {
            float delta = grid->evidence[i] == 2 ? grid->occupied : grid->free;
            grid->odds[i] = fmaxf(grid->low, fminf(grid->high, grid->odds[i] + delta));
            grid->seen[i] = 1;
        }
    }
}

void grid_read(const FactoryGrid *grid, int8_t *out)
{
    size_t count = (size_t)grid->width * grid->height;
    for (size_t i = 0; i < count; i++) {
        out[i] = grid->seen[i] ? (int8_t)nearbyintf(100.f / (1.f + expf(-grid->odds[i]))) : -1;
    }
}

int grid_save_pgm(const FactoryGrid *grid, const char *path)
{
    if (!grid || !path) return 0;
    size_t count = (size_t)grid->width * (size_t)grid->height;
    int8_t *values = malloc(count);
    if (!values) return 0;
    grid_read(grid, values);
    uint8_t *pixels = (uint8_t *)values;
    for (size_t i = 0; i < count; i++) {
        int value = values[i];
        pixels[i] = value >= 65 ? 0 : (value >= 0 && value <= 19 ? 254 : 205);
    }
    FILE *f = fopen(path, "wb");
    if (!f) { free(values); return 0; }
    int ok = fprintf(f, "P5\n%d %d\n255\n", grid->width, grid->height) > 0;
    for (int row = grid->height - 1; ok && row >= 0; row--) {
        ok = fwrite(pixels + (size_t)row * (size_t)grid->width, 1,
                    (size_t)grid->width, f) == (size_t)grid->width;
    }
    if (fclose(f) != 0) ok = 0;
    free(values);
    return ok;
}
