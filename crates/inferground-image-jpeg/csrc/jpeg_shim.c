/* JPEG decoding for inferground-image over the libjpeg API, set up as Pillow 11.3.0's
 * JpegDecode.c is: default DCT method (integer slow), default fancy upsampling, output in
 * the image's own mode (grayscale "L", RGB for YCbCr and RGB images, CMYK for CMYK and YCCK
 * images); the caller converts L and CMYK to RGB as Image.convert("RGB") does. */
#include <setjmp.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "jpeglib.h"
#include "jerror.h"

struct dsimg_error {
  struct jpeg_error_mgr pub;
  jmp_buf jump;
  char *message;
  size_t message_len;
};

static void dsimg_error_exit(j_common_ptr cinfo) {
  struct dsimg_error *err = (struct dsimg_error *)cinfo->err;
  char buffer[JMSG_LENGTH_MAX];
  (*cinfo->err->format_message)(cinfo, buffer);
  snprintf(err->message, err->message_len, "%s", buffer);
  longjmp(err->jump, 1);
}

/* Warnings: a stream that ends early is an error (Pillow refuses truncated images by
 * default); the others are ignored, as Pillow's decoder ignores them. */
static void dsimg_emit_message(j_common_ptr cinfo, int level) {
  if (level < 0 && cinfo->err->msg_code == JWRN_JPEG_EOF) {
    dsimg_error_exit(cinfo);
  }
}

static void dsimg_output_message(j_common_ptr cinfo) { (void)cinfo; }

/* Decode `data` into a malloc'ed buffer of width * height * components bytes (free it with
 * dsimg_jpeg_free). Returns 0 on success, 1 on a decoding error (message filled in), 2 when
 * the image has more than max_pixels pixels (width and height filled in). */
int dsimg_jpeg_decode(const unsigned char *data, size_t len, unsigned long long max_pixels,
                      unsigned char **out, unsigned *width, unsigned *height, unsigned *components,
                      char *message, size_t message_len) {
  struct jpeg_decompress_struct cinfo;
  struct dsimg_error err;
  unsigned char *volatile pixels = NULL;
  *out = NULL;
  memset(&cinfo, 0, sizeof(cinfo));
  cinfo.err = jpeg_std_error(&err.pub);
  err.pub.error_exit = dsimg_error_exit;
  err.pub.emit_message = dsimg_emit_message;
  err.pub.output_message = dsimg_output_message;
  err.message = message;
  err.message_len = message_len;
  if (setjmp(err.jump)) {
    jpeg_destroy_decompress(&cinfo);
    free(pixels);
    return 1;
  }
  jpeg_create_decompress(&cinfo);
  jpeg_mem_src(&cinfo, data, (unsigned long)len);
  jpeg_read_header(&cinfo, TRUE);
  *width = cinfo.image_width;
  *height = cinfo.image_height;
  if ((unsigned long long)cinfo.image_width * cinfo.image_height > max_pixels) {
    jpeg_destroy_decompress(&cinfo);
    return 2;
  }
  switch (cinfo.jpeg_color_space) {
    case JCS_GRAYSCALE:
      cinfo.out_color_space = JCS_GRAYSCALE;
      break;
    case JCS_CMYK:
    case JCS_YCCK:
      cinfo.out_color_space = JCS_CMYK;
      break;
    default:
      cinfo.out_color_space = JCS_RGB;
      break;
  }
  jpeg_start_decompress(&cinfo);
  *components = (unsigned)cinfo.output_components;
  size_t row = (size_t)cinfo.output_width * cinfo.output_components;
  pixels = malloc(row * cinfo.output_height);
  if (pixels == NULL) {
    snprintf(message, message_len, "out of memory");
    jpeg_destroy_decompress(&cinfo);
    return 1;
  }
  while (cinfo.output_scanline < cinfo.output_height) {
    JSAMPROW rows[1] = {pixels + row * cinfo.output_scanline};
    jpeg_read_scanlines(&cinfo, rows, 1);
  }
  jpeg_finish_decompress(&cinfo);
  jpeg_destroy_decompress(&cinfo);
  *out = pixels;
  return 0;
}

void dsimg_jpeg_free(unsigned char *pixels) { free(pixels); }
