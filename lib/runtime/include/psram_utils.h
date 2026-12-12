#ifndef PSRAM_UTILS_H
#define PSRAM_UTILS_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "config.h"

void psram_init(void);
void* psram_malloc(size_t size);
void* psram_calloc(size_t nmemb, size_t size);
void psram_free(void* ptr);
size_t psram_get_total_size(void);
size_t psram_get_free_size(void);

#endif