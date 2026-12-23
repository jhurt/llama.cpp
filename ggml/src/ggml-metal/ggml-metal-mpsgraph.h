#pragma once

#include "ggml.h"
#include "ggml-metal-device.h"

#ifdef __cplusplus
extern "C" {
#endif

//
// MPSGraph based implementation of GGML_OP_FLASH_ATTN_EXT
//
// enabled with GGML_METAL_MPSGRAPH_SDPA=1, requires macOS 15
//
// note: the SDPA op takes no strides, so strided inputs are copied into contiguous scratch buffers
//       before they are fed to MPSGraph
//

// true when the runtime flag is set and this system has the MPSGraph SDPA op
bool ggml_metal_mpsgraph_sdpa_enabled(void);

// true when the op can be encoded with the MPSGraph SDPA path
bool ggml_metal_mpsgraph_sdpa_supported(const struct ggml_tensor * op);

// encode the op with the MPSGraph SDPA path, returns 0 if the op is not supported and nothing is encoded
// q_id / k_id / v_id: the buffers to feed, the op inputs themselves or their contiguous copies
// cmd_buf_out: set to a new command buffer when MPSGraph moved the graph to one (commitAndContinue)
int ggml_metal_mpsgraph_sdpa_encode(ggml_metal_device_t dev,
                                    ggml_metal_cmd_buf_t cmd_buf,
                                    ggml_metal_cmd_buf_t * cmd_buf_out,
                                    const struct ggml_tensor * op,
                                    struct ggml_metal_buffer_id q_id,
                                    struct ggml_metal_buffer_id k_id,
                                    struct ggml_metal_buffer_id v_id);

#ifdef __cplusplus
}
#endif
