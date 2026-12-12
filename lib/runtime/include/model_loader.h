#ifndef MODEL_LOADER_H
#define MODEL_LOADER_H

#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include "esp_err.h"
#include "esp_partition.h"
#include "esp_log.h"
#include "psram_utils.h"
#include "config.h"

typedef enum
{
    OP_CONV = 0,
    OP_PW = 1,
    OP_DW = 2,
    OP_RELU6 = 3,
    OP_ADD = 4,
    OP_GAP = 5,
    OP_FC = 6
} layer_type_t;

typedef struct
{
    float *input;
    bool save_residual;
    struct
    {
        float *w_grad;
        float *b_grad;
    } grad;
} layer_runtime_t;

typedef struct
{
    layer_type_t type;
    const char *name;
    union
    {
        struct
        {
            float *weight;
            float *bias;
            int in_ch;
            int out_ch;
            int kernel;
            int stride;
        } conv;
        struct
        {
            float *weight;
            float *bias;
            int channels;
            int kernel;
            int stride;
        } dw;
        struct
        {
            int channels;
        } relu;
        struct
        {
            int channels;
        } add;
        struct
        {
            int channels;
        } gap;
        struct
        {
            float *weight;
            float *bias;
            int in_ch;
            int out_ch;
        } fc;
    } param;
    int in_len;
    int out_len;
    int in_size;
    int out_size;
    layer_runtime_t rt;
} layer_t;

typedef struct
{
    layer_t *layers;
    int num_layers;
} model_graph_t;

typedef struct __attribute__((packed))
{
    char name[16];
    uint32_t type;
    int param[8];
    uint32_t offsets[4];
} layer_graph_t;

extern void *psram_base;
extern size_t model_size;
extern model_graph_t g_model_graph;

esp_err_t model_loader_init(void);
void model_loader_deinit(void);

#endif