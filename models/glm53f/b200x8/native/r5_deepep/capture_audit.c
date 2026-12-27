#include <cuda_runtime_api.h>
#include <cupti.h>
#include <stdint.h>
#include <stdio.h>

enum { MAX_ERRORS = 12 };

typedef struct {
    CUpti_SubscriberHandle subscriber;
    uint32_t layer;
    uint32_t phase;
    uint32_t errors;
    int enabled;
    int state_reported;
} Audit;

static _Thread_local Audit audit;

static void CUPTIAPI callback(void *user, CUpti_CallbackDomain domain, CUpti_CallbackId id,
                             const void *data) {
    const CUpti_CallbackData *event = data;
    Audit *owner = user;
    if (owner != &audit || !owner->enabled || !event || event->callbackSite != CUPTI_API_EXIT
        || !event->functionReturnValue || owner->errors >= MAX_ERRORS
        || (domain != CUPTI_CB_DOMAIN_DRIVER_API && domain != CUPTI_CB_DOMAIN_RUNTIME_API))
        return;
    const int status = *(const int *)event->functionReturnValue;
    if (!status || (domain == CUPTI_CB_DOMAIN_DRIVER_API && status == CUDA_ERROR_NOT_READY)
        || (domain == CUPTI_CB_DOMAIN_RUNTIME_API && status == cudaErrorNotReady))
        return;
    ++owner->errors;
    fprintf(stderr, "R5_CAPTURE_API_ERROR seq=%u phase=%u layer=%u domain=%d id=%u api=%s status=%d\n",
            owner->errors, owner->phase, owner->layer, (int)domain, (unsigned)id,
            event->functionName ? event->functionName : "unknown", status);
    fflush(stderr);
}

int r5_capture_audit_begin(void) {
    if (audit.enabled) return -1001;
    audit = (Audit){.layer = UINT32_MAX};
    CUptiResult result = cuptiSubscribe(&audit.subscriber, callback, &audit);
    if (result != CUPTI_SUCCESS) return result;
    result = cuptiEnableDomain(1, audit.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API);
    if (result == CUPTI_SUCCESS)
        result = cuptiEnableDomain(1, audit.subscriber, CUPTI_CB_DOMAIN_DRIVER_API);
    if (result != CUPTI_SUCCESS) {
        cuptiUnsubscribe(audit.subscriber);
        return result;
    }
    audit.enabled = 1;
    return 0;
}

void r5_capture_audit_phase(cudaStream_t stream, uint32_t phase, uint32_t layer) {
    if (!audit.enabled) return;
    audit.phase = phase;
    audit.layer = layer;
    enum cudaStreamCaptureStatus state = cudaStreamCaptureStatusNone;
    const cudaError_t status = cudaStreamIsCapturing(stream, &state);
    if (!audit.state_reported && (status != cudaSuccess || state != cudaStreamCaptureStatusActive)) {
        audit.state_reported = 1;
        fprintf(stderr, "R5_CAPTURE_STATE phase=%u layer=%u cuda_status=%d state=%d\n",
                phase, layer, (int)status, (int)state);
        fflush(stderr);
    }
}

int r5_capture_audit_end(void) {
    if (!audit.enabled) return -1001;
    audit.enabled = 0;
    CUptiResult status = cuptiUnsubscribe(audit.subscriber);
    fprintf(stderr, "R5_CAPTURE_AUDIT_END errors=%u non_active=%d status=%d\n",
            audit.errors, audit.state_reported, (int)status);
    fflush(stderr);
    return status;
}
