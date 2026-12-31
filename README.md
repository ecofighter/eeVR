# eeVR

Blender addon to render 360° and 180° images and videos in eevee engine with support for stereoscopic rendering.

## Getting Started

You will need to get [**Blender 3.6 or higher**](https://www.blender.org), install it, download the zip file from this GitHub,
load the addon into Blender by installing the zip file in Blender Preferences > Add-ons > Install from Disk
(Install in versions before 4.2), search for "eeVR" and click the checkbox to enable it.
In Blender 4.2 or higher it is installed as an extension. Remove an older eeVR first, if it was installed as a legacy add-on.
A eeVR panel will appear in the Properties' **Render tab**, FOV value adjustment, and buttons for rendering stills and animations.
**The rendered images/image sequences will be stored at the path of the Output properties**.

**NOTE** : The eeVR panel appears only when the render engine is EEVEE or WORKBENCH.

![Tool Panel](img/render-panel.jpg "Render Panel")

### Rendering

**Render Image** and **Render Animation** do not freeze Blender. Each view is drawn by Blender's own render job, and a progress bar with the remaining time is shown in the panel and the status bar.
All input of the window is ignored meanwhile, press **Esc** to cancel. The 3D viewports are hidden to free their video memory and restored afterwards.

- **Output** : The images are stored as set in the **Output** properties (path, `#` digits, file format), like Blender's own renders. A single image is stored in the same folder as `<blend name> <time>`. Video formats are not supported.
- **Overwrite Existing Frames** : This is Blender's own option. Disable it to skip the frames that are already there, so that an interrupted render can be continued. Rendering is refused if the existing frames have another size. Other changes to the settings or the scene are not detected.
- **Render in Separate Process (Keep Editing)** : Renders the animation in another Blender process, so that you can keep working. The file has to be saved, and it needs more video memory. The process keeps running when Blender is closed.

### Stitch Margin

An angle for seam blending.

Stitch Margin = 5°

![Front](img/front.jpg "Front") + ![Sides](img/sides.jpg "Sides") = ![Front And Sides](img/frontandsides.jpg "Front And Sides")

Final Image

![Final Image](img/finalimage.jpg "Final Image")

### Resolution scales per view

The resolution is calculated so that the angle of view of each camera (front, back, top, bottom, and side) fits the final rendering resolution.

There is no shortage of resolution, but it's slightly excessive. Setting it to around 90% doesn't result in a noticeable lack of resolution.

To reduce rendering time, it's advisable to specify the lowest possible resolution for non-front-facing renderings with lower importance.

You can set it from 1% to a maximum of 100%.

### Front View FOV

You can specify a field of view (FOV) greater than 90° but less than 160° exclusively for the front view.

Since rendering the front view is typically crucial, having a wider FOV for the front view in a single rendering pass can push the boundaries with other
views to the corners of the field of view, improving quality.

If the front view FOV is greater than the horizontal FOV, the side view rendering is omitted. Similarly, if it's greater than the vertical FOV,
the top and bottom views' rendering is omitted. If both conditions are met, the front view rendering occurs only once.
In this case, the FOV is clipped to whichever is larger between the horizontal and vertical FOVs.

**NOTE** : This feature is active only when horizontal FOV is less than 270 degrees.

### Applies Parallax For Side And Rear

When enabled, it allows for noticeable seams or blending artifacts in side and rear views' margins to introduce collect parallax at over HFOV 180 rendering.

This switch only available if Horizontal FOV greater than 180° and stereo rendering is active.

### 'Top is RightEye' switch

When enabled, in 'Top-Bottom' mode of stereo rendering, the right-eye image is positioned above.

By default, when it's turned off, the left-eye image is placed above, and the right-eye image is positioned below.

By the way, in the side-by-side mode, you can swap the left and right by checking the "Cross-Eyed" option in the Output Properties.

### Keep in mind

If you have suggestions for future updates or come across any bugs don't hesitate to open up a "new issue" in the issue tab or write me an email at [andriux19960823@gmail.com](mailto:andriux19960823@gmail.com).

## License

This project is licensed under the GNU General Public License v3.0 - see the [LICENSE.md](LICENSE.md) file for details.

## Acknowledgments

- The image conversion OpenGL shader was originally created by [Xyene](https://github.com/Xyene) and modified for use in Blender so thank you.
