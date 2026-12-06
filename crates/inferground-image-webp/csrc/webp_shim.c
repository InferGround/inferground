/* WebP decoding for inferground-image as Pillow 11.3.0 opens WebP: through the animation
 * decoder (WebPAnimDecoder, RGBA, not premultiplied), taking the first frame of the canvas;
 * Image.convert("RGB") then drops the alpha channel, so only R, G and B are returned. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "webp/decode.h"
#include "webp/demux.h"

/* Decode `data` into a malloc'ed buffer of width * height * 3 bytes (free it with
 * dsimg_webp_free). Returns 0 on success, 1 on a decoding error (message filled in), 2 when
 * the canvas has more than max_pixels pixels (width and height filled in). */
int dsimg_webp_decode(const unsigned char *data, size_t len, unsigned long long max_pixels,
                      unsigned char **out, unsigned *width, unsigned *height, char *message,
                      size_t message_len) {
  WebPData input = {data, len};
  WebPAnimDecoderOptions options;
  WebPAnimDecoder *dec;
  WebPAnimInfo info;
  uint8_t *frame = NULL;
  int timestamp = 0;
  *out = NULL;
  if (!WebPAnimDecoderOptionsInit(&options)) {
    snprintf(message, message_len, "libwebp ABI mismatch");
    return 1;
  }
  options.color_mode = MODE_RGBA;
  options.use_threads = 0;
  dec = WebPAnimDecoderNew(&input, &options);
  if (dec == NULL) {
    snprintf(message, message_len, "invalid or unsupported WebP data");
    return 1;
  }
  if (!WebPAnimDecoderGetInfo(dec, &info)) {
    snprintf(message, message_len, "cannot read the WebP header");
    WebPAnimDecoderDelete(dec);
    return 1;
  }
  *width = info.canvas_width;
  *height = info.canvas_height;
  if ((unsigned long long)info.canvas_width * info.canvas_height > max_pixels) {
    WebPAnimDecoderDelete(dec);
    return 2;
  }
  if (!WebPAnimDecoderGetNext(dec, &frame, &timestamp)) {
    snprintf(message, message_len, "corrupt WebP data");
    WebPAnimDecoderDelete(dec);
    return 1;
  }
  size_t pixels = (size_t)info.canvas_width * info.canvas_height;
  unsigned char *rgb = malloc(pixels * 3);
  if (rgb == NULL) {
    snprintf(message, message_len, "out of memory");
    WebPAnimDecoderDelete(dec);
    return 1;
  }
  for (size_t i = 0; i < pixels; i++) {
    memcpy(rgb + 3 * i, frame + 4 * i, 3);
  }
  WebPAnimDecoderDelete(dec);
  *out = rgb;
  return 0;
}

void dsimg_webp_free(unsigned char *pixels) { free(pixels); }
