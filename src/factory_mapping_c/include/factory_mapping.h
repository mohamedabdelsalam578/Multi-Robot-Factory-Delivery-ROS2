#ifndef FACTORY_MAPPING_H
#define FACTORY_MAPPING_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int width, height;
    double resolution, origin_x, origin_y;
    double max_range, sensor_offset;
    float occupied, free, low, high;
    float *odds;
    uint8_t *seen, *evidence;
} FactoryGrid;

typedef struct {
    const double *ranges;
    size_t size;
    double angle, increment, minimum, maximum;
} FactoryScan;

typedef struct FactorySlam FactorySlam;
typedef struct FactoryWalls FactoryWalls;

FactoryGrid *grid_create(int width, int height, double res, double x, double y,
    double max_range, double sensor_offset, float occupied, float free, float low, float high);
void grid_destroy(FactoryGrid *grid);
void grid_scan(FactoryGrid *grid, const double pose[3], const FactoryScan *scan);
void grid_read(const FactoryGrid *grid, int8_t *out);
int grid_save_pgm(const FactoryGrid *grid, const char *path);

FactorySlam *slam_create(int width, int height, double res, double x, double y);
void slam_destroy(FactorySlam *slam);
int slam_scan(FactorySlam *slam, const double prior[3], const FactoryScan *scan, double pose[3]);
void slam_read(const FactorySlam *slam, int8_t *out);

size_t icp_scan_to_points(const FactoryScan *scan, double laser_x, int step,
    double *out_xy, size_t max_points);
FactoryWalls *walls_create(const uint8_t *occupied, int height, int width,
    double resolution, double origin_x, double origin_y, double max_distance);
void walls_destroy(FactoryWalls *walls);
int icp_localize(const double *scan_xy, size_t n_points, const double guess[3],
    const FactoryWalls *walls, int iterations, double max_distance,
    double pose_out[3], double *rms_out, double *matched_out, int *iters_out);
int icp_relocalize(const double *scan_xy, size_t n_points, const double guess[3],
    const FactoryWalls *walls, double xy_range, double xy_step,
    double yaw_range, double yaw_step, int keep,
    double pose_out[3], double *rms_out, double *matched_out, int *iters_out);

#endif
