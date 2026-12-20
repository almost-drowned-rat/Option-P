#ifndef PS2GPU_PRESENT_REUSE_H
#define PS2GPU_PRESENT_REUSE_H

/* PRESENT REUSE (vulkan_display.cpp FinishPresent): a game holds a picture over several vertical blanks, and each
   present ran the whole post chain (anti-aliasing, bloom, the label, scaling + sharpening) again on the same picture -
   God of War II at 5x, 2026-12-15: ~74 presents a second for ~34 new pictures, 2.9 ms of post a present. A present
   whose inputs are all the ones of the last present that ran the chain shows that chain's finished picture again:
   only the window's blit and what is drawn over it (the overlay) run. The same input through the same deterministic
   chain gives the same picture, so what is shown does not change. PS2HOST_PRESENT_REUSE=0 turns it off.

   Everything the chain's result depends on is here; a present that cannot say what its picture is (serial 0: the
   software picture, RepeatLast, a renderer that does not know) never reuses. Pure, so it is tested without a GPU
   (gpu/tests/renderer_tests.cpp). */

#include <cstdint>

namespace ps2gpu {

struct PresentInputs {
    // The source picture: the renderer's content serial of the image shown (GsRenderer::DisplayedSerial - it changes
    // whenever anything was written into the image, and no two images share one; 0 not known), the image itself,
    // and the part of it shown (SetPictureCrop's edge left out: its size, and the crop).
    std::uint64_t serial = 0;
    std::uint64_t image = 0;
    std::uint32_t width = 0, height = 0;
    std::uint32_t crop_x = 0, crop_y = 0;
    // The picture's size in the window (the letterbox's inside): the label's and the scaling's output size.
    std::uint32_t shown_w = 0, shown_h = 0;
    // The post settings, as the chain is run with them.
    int anti_aliasing = 0;          // Display::AntiAliasing
    int bloom = 0;                  // BLOOM STRENGTH, 0 off
    float sharpening = -1.0f;       // RCAS's stops, below 0 none
    int upscaling = 0;              // Display::Upscaling
    std::uint64_t label_generation = 0;     // SetPictureLabel's content (it counts each change)
    std::uint32_t failed = 0;       // the effects that could not be made (each a bit): shown without them
    // The display's post images and swapchain as made (counted each time any is made again or let go): the kept
    // result is one of those images.
    std::uint64_t chain_epoch = 0;
};

/* Whether a present with inputs `now` may show the result of the chain run with `kept`: every input the same, and
   the picture's serial known. */
inline bool SamePresentInputs(const PresentInputs& now, const PresentInputs& kept) {
    return now.serial != 0 && now.serial == kept.serial && now.image == kept.image && now.width == kept.width &&
           now.height == kept.height && now.crop_x == kept.crop_x && now.crop_y == kept.crop_y &&
           now.shown_w == kept.shown_w && now.shown_h == kept.shown_h && now.anti_aliasing == kept.anti_aliasing &&
           now.bloom == kept.bloom && now.sharpening == kept.sharpening && now.upscaling == kept.upscaling &&
           now.label_generation == kept.label_generation && now.failed == kept.failed &&
           now.chain_epoch == kept.chain_epoch;
}

}  // namespace ps2gpu

#endif
