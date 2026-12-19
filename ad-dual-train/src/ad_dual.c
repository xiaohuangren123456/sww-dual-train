/*
 * ad_dual.c - Persistent two-core worker pool with a generic range-split dispatcher.
 */
#include "ad_dual.h"
#include "ad_config.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "esp_log.h"
#include "esp_timer.h"

#define AD_DUAL_TASK_STACK 4096

static const char *TAG = "ad_dual";

bool g_ad_use_dual = false;

typedef struct {
    ad_range_fn_t fn;
    void         *ctx;
    int           start, end;
    uint64_t      exec_us;
} job_t;

static SemaphoreHandle_t s_launch[2];
static SemaphoreHandle_t s_done[2];
static TaskHandle_t      s_tasks[2];
static job_t             s_jobs[2];
static bool              s_ready;

bool ad_dual_has_dsp(void)
{
#if __has_include("esp_dsp.h")
    return true;
#else
    return false;
#endif
}

static void worker(void *pv)
{
    int id = (int)(intptr_t)pv;
    while (1) {
        xSemaphoreTake(s_launch[id], portMAX_DELAY);
        job_t *j = &s_jobs[id];
        uint64_t t0 = esp_timer_get_time();
        j->fn(j->ctx, id, j->start, j->end);
        j->exec_us = esp_timer_get_time() - t0;
        xSemaphoreGive(s_done[id]);
    }
}

esp_err_t ad_dual_init(void)
{
    if (s_ready) return ESP_OK;
    for (int i = 0; i < 2; i++) {
        s_launch[i] = xSemaphoreCreateBinary();
        s_done[i]   = xSemaphoreCreateBinary();
        if (!s_launch[i] || !s_done[i]) return ESP_ERR_NO_MEM;
    }
    BaseType_t cur = xPortGetCoreID();
    UBaseType_t prio = uxTaskPriorityGet(NULL);
    if (xTaskCreatePinnedToCore(worker, "adw0", AD_DUAL_TASK_STACK, (void *)0, prio, &s_tasks[0], cur) != pdPASS ||
        xTaskCreatePinnedToCore(worker, "adw1", AD_DUAL_TASK_STACK, (void *)1, prio, &s_tasks[1], (cur + 1) % 2) != pdPASS) {
        ESP_LOGE(TAG, "worker create FAILED");
        return ESP_ERR_NO_MEM;
    }
    esp_err_t err = ad_gemm_init();
    if (err != ESP_OK) return err;
    s_ready = true;
    ESP_LOGI(TAG, "pool ready: cores=(%d,%d), esp-dsp=%s",
             (int)cur, (int)((cur + 1) % 2), ad_dual_has_dsp() ? "yes" : "no");
    return ESP_OK;
}

void ad_dual_deinit(void)
{
    if (!s_ready) return;
    for (int i = 0; i < 2; i++) {
        vTaskDelete(s_tasks[i]);
        vSemaphoreDelete(s_launch[i]);
        vSemaphoreDelete(s_done[i]);
    }
    ad_gemm_deinit();
    s_ready = false;
}

void ad_parallel_for(ad_range_fn_t fn, void *ctx, int n, int align, bool allow_dual,
                     uint64_t *c0_us, uint64_t *c1_us)
{
    if (c0_us) *c0_us = 0;
    if (c1_us) *c1_us = 0;
    if (n <= 0) return;
    if (align < 1) align = 1;
    int half = (n / 2) / align * align;
    if (!(g_ad_use_dual && allow_dual && s_ready) || half == 0) {
        fn(ctx, 0, 0, n);
        return;
    }
    s_jobs[0] = (job_t){ .fn = fn, .ctx = ctx, .start = 0,    .end = half };
    s_jobs[1] = (job_t){ .fn = fn, .ctx = ctx, .start = half, .end = n };
    xSemaphoreGive(s_launch[0]);
    xSemaphoreGive(s_launch[1]);
    xSemaphoreTake(s_done[0], portMAX_DELAY);
    xSemaphoreTake(s_done[1], portMAX_DELAY);
    if (c0_us) *c0_us = s_jobs[0].exec_us;
    if (c1_us) *c1_us = s_jobs[1].exec_us;
}
