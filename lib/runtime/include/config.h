#ifndef PROJECT_CONFIG_H
#define PROJECT_CONFIG_H

#define DATASET_NAME "data_set"

#define LEARNING_RATE 0.001f

#define CORE_TASK_STACK 1024

#define MAX_PROFILE_LAYERS 32
#define MAX_PROFILE_NAME_LEN 32

#define SPI_FLASH_SEC_SIZE 4096

#define ALIGN 32
#define HEADER_SIZE 24

#define NUM_CLASSES 6
#define NUM_SAMPLES 120

#define WARMUP_RUNS 10

#define ENABLE_GRAD_LOG 0
#define ENABLE_TENSOR_LOG 0

/* ============================================================
 * Runtime configuration
 * ============================================================ */

/*
 * Enable execution-time profiling.
 *
 * 0: disabled
 * 1: enabled
 */
#ifndef ENABLE_PROFILE
#define ENABLE_PROFILE 1
#endif

/*
 * Enable dual-core execution.
 *
 * 0: single-core execution
 * 1: dual-core execution
 */
#ifndef ENABLE_MULTICORE
#define ENABLE_MULTICORE 1
#endif

/*
 * Enable internal SRAM parameter/gradient buffers.
 *
 * 0: parameters and gradients remain in their original memory
 * 1: parameters and gradients are copied to reusable SRAM buffers
 */
#ifndef ENABLE_SRAM_PARAM
#define ENABLE_SRAM_PARAM 0
#endif

#endif