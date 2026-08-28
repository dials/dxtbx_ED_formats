"""Format classes for generic TIFF images plus implementations for specific
detectors producing electron diffraction data.

Two parallel trees of format classes are defined here. FormatTIFFgeneric and
its subclasses read datasets consisting of one single page TIFF per image,
while FormatMultiPageTIFFgeneric and its subclasses read datasets in which a
whole sequence is contained in one multi-page TIFF. The multi-page tree is
based on FormatTIFFMultipage.py by Takanori Nakane
(https://github.com/GKLabIPR/MicroED/blob/main/scripts/FormatTIFFMultipage.py).

Each detector is described once, by a mixin class that provides the models and
the tests used to recognise the images, and that mixin is then combined with
whichever of the two base classes are relevant. The UED instruments record
stills, so they have no multi-page class.
"""

from __future__ import annotations

import os
import re
import warnings

import numpy as np
from dxtbx import flumpy
from dxtbx.format.Format import Format
from dxtbx.format.FormatMultiImage import FormatMultiImage
from dxtbx.format.FormatStill import FormatStill
from dxtbx.masking import mask_untrusted_rectangle
from dxtbx.model.beam import Probe
from dxtbx.model.detector import Detector
from scitbx.array_family import flex

try:
    import tifffile
except ImportError:
    tifffile = None


# If this environment variable is set, the slow axis of every image read by
# the format classes in this file is flipped. This is required for data that
# was originally recorded as MRC and then converted to TIFF by mrc2tif from
# the IMOD suite, which flips the slow axis on conversion.
IMOD_FLIPSLOW = "IMOD_FLIPSLOW_TIFF"


def check_environment_variable(cls):
    """Utility function to determine whether an expected environment variable
    has been set to activate the use of a particular plugin class. If not, but
    this function has been called, warn that the format class is not activated.
    """

    name = cls.__name__
    var = cls.check_environment

    if os.getenv(var) is None:
        warnings.warn(
            f"To use the the Format plugin {name} to read this image,"
            f"the environment variable {var} must be set"
        )
        return False

    return True


def understand_tiff(cls, image_file, multi_page):
    """Shared implementation of understand() for the format classes here.
    Check the number of pages in the file, the shape of the first page and any
    class-specific tests, and finally whether the environment variable that
    activates the class has been set."""

    if not tifffile:
        print(
            f"{cls.__name__} is installed but the required library tifffile "
            "is not available"
        )
        return False

    try:
        with tifffile.TiffFile(image_file) as tif:
            if multi_page:
                if len(tif.pages) < 2:
                    return False
            else:
                if len(tif.pages) != 1 or len(tif.series) != 1:
                    return False
            page = tif.pages[0]
            if cls.image_shape is not None and page.shape != cls.image_shape:
                return False
            if not cls._understand_page(page):
                return False
    except (tifffile.TiffFileError, AssertionError, IndexError, KeyError):
        return False

    if cls.check_environment is None:
        return True

    return check_environment_variable(cls)


class _TIFFReaderMixin:
    """Behaviour shared by the single page and the multi-page base classes:
    recognising an image and converting a page of the TIFF into the raw data
    expected by dxtbx."""

    # The expected shape of a TIFF page, as (slow, fast). None matches any
    # shape.
    image_shape = None

    # The environment variable that must be set to activate the class. None
    # means that the class is always active.
    check_environment = None

    @classmethod
    def _understand_page(cls, page):
        """Hook for detector-specific checks on the first page of the TIFF,
        performed in addition to the image_shape test"""

        return True

    def _convert_raw_data(self, raw_data):
        """Convert a page of the TIFF, read as a numpy array, into the flex
        array (or tuple of flex arrays, for a multi-panel detector) expected
        by dxtbx"""

        if os.getenv(IMOD_FLIPSLOW) is not None:
            raw_data = np.flip(raw_data, 0)

        return flumpy.from_numpy(np.ascontiguousarray(raw_data, dtype=float))


class _SplitPanels:
    """Mixin for detectors whose images are divided into multiple panels. The
    panel extents are recorded in self.coords and the full image size in
    self._array_size by the _detector method."""

    def _convert_raw_data(self, raw_data):
        raw_data = super()._convert_raw_data(raw_data)
        raw_data.reshape(flex.grid(self._array_size[1], self._array_size[0]))

        self._raw_data = []

        d = self.get_detector()
        for panel in d:
            xmin, ymin, xmax, ymax = self.coords[panel.get_name()]
            self._raw_data.append(raw_data[ymin:ymax, xmin:xmax])

        return tuple(self._raw_data)


class FormatTIFFgeneric(_TIFFReaderMixin, Format):
    """General-purpose single page TIFF image reader using tifffile. This will
    clash with the dxtbx FormatTIFF tree for Rigaku/Bruker TIFFs. Intended as a
    base class for functional TIFF readers"""

    @classmethod
    def understand(cls, image_file):
        """Check to see if this looks like a TIFF format image with a single page"""

        return understand_tiff(cls, image_file, multi_page=False)

    def _beam(self):
        raise NotImplementedError

    def _detector(self):
        raise NotImplementedError

    def get_raw_data(self):
        """Get the pixel intensities"""

        return self._convert_raw_data(tifffile.imread(self._image_file))

    def _scan(self):
        """Dummy scan for this image"""

        fname = os.path.split(self._image_file)[-1]
        # assume that the final number before the extension is the image number
        s = fname.split("_")[-1].split(".")[0]
        try:
            index = int(re.match(".*?([0-9]+)$", s).group(1))
        except AttributeError:
            index = 1
        exposure_times = 0.0
        frame = index - 1
        # Dummy scan with a 0.5 deg image
        oscillation = (frame * 0.5, 0.5)
        epochs = [0]
        return self._scan_factory.make_scan(
            (index, index), exposure_times, oscillation, epochs, deg=True
        )


class FormatMultiPageTIFFgeneric(FormatMultiImage, _TIFFReaderMixin, Format):
    """General-purpose multi-page TIFF image reader using tifffile, where the
    pages of a single file form a rotation sequence. Intended as a base class
    for functional TIFF readers"""

    # Dummy oscillation width in degrees per frame
    dummy_oscillation = 0.5

    def __init__(self, image_file, **kwargs):
        FormatMultiImage.__init__(self, **kwargs)
        Format.__init__(self, image_file, **kwargs)

    @classmethod
    def understand(cls, image_file):
        """Check to see if this looks like a TIFF format image with more than
        one page"""

        return understand_tiff(cls, image_file, multi_page=True)

    def _start(self):
        with tifffile.TiffFile(self._image_file) as tif:
            self._nframes = len(tif.pages)

    def _beam(self):
        raise NotImplementedError

    def _detector(self):
        raise NotImplementedError

    def get_num_images(self):
        return self._nframes

    def get_raw_data(self, index=None):
        """Get the pixel intensities for the page at the given index"""

        if index is None:
            index = 0
        return self._convert_raw_data(tifffile.imread(self._image_file, key=index))

    def _scan(self):
        """Dummy scan for the sequence contained in this file"""

        exposure_times = 0.0
        oscillation = (0.0, self.dummy_oscillation)
        epochs = [0] * self._nframes
        return self._scan_factory.make_scan(
            (1, self._nframes), exposure_times, oscillation, epochs, deg=True
        )


class _Merlin:
    """Definitions for experimental TIFF images from a Quantum Detectors
    Merlin detector. We have limited information about the data format at
    present.

    The header does not contain useful information about the geometry, therefore
    we will construct dummy objects and expect to override on import using
    site.phil.

    WARNING: this format is not very specific so an environment variable,
    QD_MERLIN_TIFF, must be set, otherwise this will pick up *any* TIFF file
    containing 512x512 pixel images.
    """

    check_environment = "QD_MERLIN_TIFF"
    image_shape = (512, 512)

    def _goniometer(self):
        """Dummy goniometer, 'vertical' as the images are viewed. Not completely
        sure about the handedness yet"""

        return self._goniometer_factory.known_axis((0, 1, 0))

    def _beam(self):
        """Dummy beam, energy 200 keV"""

        wavelength = 0.02508
        return self._beam_factory.make_polarized_beam(
            sample_to_source=(0.0, 0.0, 1.0),
            wavelength=wavelength,
            polarization=(0, 1, 0),
            polarization_fraction=0.5,
            probe=Probe.electron,
        )

    def _detector(self):
        """Dummy detector"""

        pixel_size = 0.055, 0.055
        image_size = (512, 512)
        dyn_range = 12
        trusted_range = (0, 2**dyn_range - 1)
        beam_centre = [(p * i) / 2 for p, i in zip(pixel_size, image_size)]
        d = self._detector_factory.simple(
            "PAD", 2440, beam_centre, "+x", "-y", pixel_size, image_size, trusted_range
        )
        return d


class FormatTIFFgeneric_Merlin(_Merlin, FormatTIFFgeneric):
    """Single page TIFF images from a Quantum Detectors Merlin detector. See
    _Merlin for details."""


class FormatMultiPageTIFF_Merlin(_Merlin, FormatMultiPageTIFFgeneric):
    """Multi-page TIFF images from a Quantum Detectors Merlin detector. See
    _Merlin for details."""


class _Timepix512(_SplitPanels):
    """Definitions for experimental TIFF images from a Timepix detector with
    512x512 pixels where the central cross is excluded and the image is
    separated into 4 panels.

    WARNING: this format is not very specific so an environment variable,
    TIMEPIX512_TIFF, must be set, otherwise this will pick up *any* TIFF file
    containing 512x512 pixel images.
    """

    check_environment = "TIMEPIX512_TIFF"
    image_shape = (512, 512)

    def _detector(self):
        """Dummy detector"""
        from scitbx import matrix

        # 55 mu pixels
        pixel_size = 0.055, 0.055
        trusted_range = (-1, 65535)
        thickness = 0.3  # assume 300 mu thick

        # Initialise detector frame - dummy origin to place detector at the header
        # distance along the canonical beam direction. Dummy distance
        fast = matrix.col((1.0, 0.0, 0.0))
        slow = matrix.col((0.0, -1.0, 0.0))
        cntr = matrix.col((0.0, 0.0, -100.0))

        # shifts to go from the centre to the origin - outer pixels are 0.165 mm
        self._array_size = (512, 512)
        off_x = (self._array_size[0] / 2 - 2) * pixel_size[0]
        off_x += 2 * 0.165
        shift_x = -1.0 * fast * off_x
        off_y = (self._array_size[1] / 2 - 2) * pixel_size[1]
        off_y += 2 * 0.165
        shift_y = -1.0 * slow * off_y
        orig = cntr + shift_x + shift_y

        d = Detector()

        root = d.hierarchy()
        root.set_local_frame(fast.elems, slow.elems, orig.elems)

        self.coords = {}
        panel_idx = 0

        # set panel extent in pixel numbers and x, y mm shifts. Note that the
        # outer pixels are 0.165 mm in size. These are excluded from the panel
        # extents.
        pnl_data = []
        pnl_data.append(
            {
                "xmin": 1,
                "ymin": 1,
                "xmax": 255,
                "ymax": 255,
                "xmin_mm": 1 * 0.165,
                "ymin_mm": 1 * 0.165,
            }
        )
        pnl_data.append(
            {
                "xmin": 257,
                "ymin": 1,
                "xmax": 511,
                "ymax": 255,
                "xmin_mm": 3 * 0.165 + (511 - 257) * pixel_size[0],
                "ymin_mm": 1 * 0.165,
            }
        )
        pnl_data.append(
            {
                "xmin": 1,
                "ymin": 257,
                "xmax": 255,
                "ymax": 511,
                "xmin_mm": 1 * 0.165,
                "ymin_mm": 3 * 0.165 + (511 - 257) * pixel_size[1],
            }
        )
        pnl_data.append(
            {
                "xmin": 257,
                "ymin": 257,
                "xmax": 511,
                "ymax": 511,
                "xmin_mm": 3 * 0.165 + (511 - 257) * pixel_size[0],
                "ymin_mm": 3 * 0.165 + (511 - 257) * pixel_size[1],
            }
        )

        # redefine fast, slow for the local frame
        fast = matrix.col((1.0, 0.0, 0.0))
        slow = matrix.col((0.0, 1.0, 0.0))

        for ipanel, pd in enumerate(pnl_data):
            xmin = pd["xmin"]
            xmax = pd["xmax"]
            ymin = pd["ymin"]
            ymax = pd["ymax"]
            xmin_mm = pd["xmin_mm"]
            ymin_mm = pd["ymin_mm"]

            origin_panel = fast * xmin_mm + slow * ymin_mm

            panel_name = "Panel%d" % panel_idx
            panel_idx += 1

            p = d.add_panel()
            p.set_type("SENSOR_PAD")
            p.set_name(panel_name)
            p.set_raw_image_offset((xmin, ymin))
            p.set_image_size((xmax - xmin, ymax - ymin))
            p.set_trusted_range(trusted_range)
            p.set_pixel_size((pixel_size[0], pixel_size[1]))
            p.set_thickness(thickness)
            p.set_material("Si")
            # p.set_mu(mu)
            # p.set_px_mm_strategy(ParallaxCorrectedPxMmStrategy(mu, t0))
            p.set_local_frame(fast.elems, slow.elems, origin_panel.elems)
            p.set_raw_image_offset((xmin, ymin))
            self.coords[panel_name] = (xmin, ymin, xmax, ymax)

        return d

    def _goniometer(self):
        """Dummy goniometer, 'vertical' as the images are viewed. Not completely
        sure about the handedness yet"""

        return self._goniometer_factory.known_axis((0, 1, 0))

    def _beam(self):
        """Dummy beam, energy 200 keV"""

        wavelength = 0.02508
        return self._beam_factory.make_polarized_beam(
            sample_to_source=(0.0, 0.0, 1.0),
            wavelength=wavelength,
            polarization=(0, 1, 0),
            polarization_fraction=0.5,
            probe=Probe.electron,
        )


class FormatTIFFgeneric_Timepix512(_Timepix512, FormatTIFFgeneric):
    """Single page TIFF images from a 512x512 pixel Timepix detector. See
    _Timepix512 for details."""


class FormatMultiPageTIFF_Timepix512(_Timepix512, FormatMultiPageTIFFgeneric):
    """Multi-page TIFF images from a 512x512 pixel Timepix detector. See
    _Timepix512 for details."""


class _Timepix516:
    """Definitions for experimental TIFF images from a Timepix detector with
    516x516 pixels where the central cross is masked out.

    WARNING: this format is not very specific so an environment variable,
    TIMEPIX516_TIFF, must be set, otherwise this will pick up *any* TIFF file
    containing 516x516 pixel images.
    """

    check_environment = "TIMEPIX516_TIFF"
    image_shape = (516, 516)

    def get_static_mask(self):
        """Return the static mask that excludes the central cross of pixels."""

        mask = flex.bool(flex.grid((516, 516)), True)
        mask_untrusted_rectangle(mask, 0, 516, 255, 261)
        mask_untrusted_rectangle(mask, 255, 261, 0, 516)

        return (mask,)

    def _goniometer(self):
        """Dummy goniometer, 'vertical' as the images are viewed. Not completely
        sure about the handedness yet"""

        return self._goniometer_factory.known_axis((0, 1, 0))

    def _beam(self):
        """Dummy beam, energy 200 keV"""

        wavelength = 0.02508
        return self._beam_factory.make_polarized_beam(
            sample_to_source=(0.0, 0.0, 1.0),
            wavelength=wavelength,
            polarization=(0, 1, 0),
            polarization_fraction=0.5,
            probe=Probe.electron,
        )

    def _detector(self):
        """Dummy detector"""

        pixel_size = 0.055, 0.055
        image_size = (516, 516)
        dyn_range = 12
        trusted_range = (0, 2**dyn_range - 1)
        beam_centre = [(p * i) / 2 for p, i in zip(pixel_size, image_size)]
        d = self._detector_factory.simple(
            "PAD", 2440, beam_centre, "+x", "-y", pixel_size, image_size, trusted_range
        )
        return d


class FormatTIFFgeneric_Timepix516(_Timepix516, FormatTIFFgeneric):
    """Single page TIFF images from a 516x516 pixel Timepix detector. See
    _Timepix516 for details."""


class FormatMultiPageTIFF_Timepix516(_Timepix516, FormatMultiPageTIFFgeneric):
    """Multi-page TIFF images from a 516x516 pixel Timepix detector. See
    _Timepix516 for details."""


class _ASI:
    """Definitions for the PETS2 Glycine example, which was recorded on an
    ASI hybrid pixel detector. These images are recognised by an expected
    string in the ImageDescription tag, so no environment variable is needed.
    """

    image_shape = (516, 516)

    @classmethod
    def _understand_page(cls, page):
        ImageDescription = page.tags[270]
        return "ImageCameraName: timepix" in ImageDescription.value

    def _goniometer(self):
        """Dummy goniometer, 'vertical' as the images are viewed. Not completely
        sure about the handedness yet"""

        return self._goniometer_factory.known_axis((0, 1, 0))

    def _beam(self):
        """Dummy beam, energy 200 keV"""

        wavelength = 0.02508
        return self._beam_factory.make_polarized_beam(
            sample_to_source=(0.0, 0.0, 1.0),
            wavelength=wavelength,
            polarization=(0, 1, 0),
            polarization_fraction=0.5,
            probe=Probe.electron,
        )

    def _detector(self):
        """Dummy detector"""

        pixel_size = 0.055, 0.055
        image_size = (516, 516)
        dyn_range = 20  # XXX ?
        trusted_range = (-1, 2**dyn_range - 1)
        beam_centre = [(p * i) / 2 for p, i in zip(pixel_size, image_size)]
        d = self._detector_factory.simple(
            "PAD", 2440, beam_centre, "+x", "-y", pixel_size, image_size, trusted_range
        )
        return d


class FormatTIFFgeneric_ASI(_ASI, FormatTIFFgeneric):
    """Single page TIFF images from an ASI hybrid pixel detector. See _ASI for
    details."""


class FormatMultiPageTIFF_ASI(_ASI, FormatMultiPageTIFFgeneric):
    """Multi-page TIFF images from an ASI hybrid pixel detector. See _ASI for
    details."""


class _FEI_Tecnai_G2:
    """Definitions for the PETS2 Quartz SiO2 example, which was recorded on
    an FEI Tecnai G2 microscope with a CCD detector. These images are
    recognised by an expected string in the OlympusSIS tag, so no environment
    variable is needed.
    """

    image_shape = (1024, 1024)

    @classmethod
    def _understand_page(cls, page):
        OlympusSIS = page.tags[33560]
        return "Veleta" in OlympusSIS.value["cameraname"]

    def _goniometer(self):
        """Dummy goniometer, 'vertical' as the images are viewed. Not completely
        sure about the handedness yet"""

        return self._goniometer_factory.known_axis((0, 1, 0))

    def _beam(self):
        """Dummy beam, energy 200 keV"""

        wavelength = 0.02508
        return self._beam_factory.make_polarized_beam(
            sample_to_source=(0.0, 0.0, 1.0),
            wavelength=wavelength,
            polarization=(0, 1, 0),
            polarization_fraction=0.5,
            probe=Probe.electron,
        )

    def _detector(self):
        """Dummy detector"""

        # 2x2 binning https://cfim.ku.dk/equipment/electron_microscopy/cm100/Veleta.pdf
        pixel_size = 0.026, 0.026
        image_size = (1024, 1024)
        dyn_range = 14  # XXX ?
        trusted_range = (-1, 2**dyn_range - 1)
        beam_centre = [(p * i) / 2 for p, i in zip(pixel_size, image_size)]
        d = self._detector_factory.simple(
            "PAD", 2440, beam_centre, "+x", "-y", pixel_size, image_size, trusted_range
        )
        return d


class FormatTIFFgeneric_FEI_Tecnai_G2(_FEI_Tecnai_G2, FormatTIFFgeneric):
    """Single page TIFF images from an FEI Tecnai G2 with a Veleta CCD. See
    _FEI_Tecnai_G2 for details."""


class FormatMultiPageTIFF_FEI_Tecnai_G2(_FEI_Tecnai_G2, FormatMultiPageTIFFgeneric):
    """Multi-page TIFF images from an FEI Tecnai G2 with a Veleta CCD. See
    _FEI_Tecnai_G2 for details."""


class _Medipix512(_SplitPanels):
    """Definitions for experimental TIFF images from a Medipix detector with
    512x512 pixels where the central cross is excluded and the image is
    separated into 4 panels.

    This is very similar to the Timepix512 class, except that the gap between
    panels is 4 pixels, not 6.

    WARNING: this format is not very specific so an environment variable,
    MEDIPIX512_TIFF, must be set, otherwise this will pick up *any* TIFF file
    containing 512x512 pixel images.
    """

    check_environment = "MEDIPIX512_TIFF"
    image_shape = (512, 512)

    def _detector(self):
        """Dummy detector"""
        from scitbx import matrix

        # 55 mu pixels
        pixel_size = 0.055, 0.055
        trusted_range = (-1, 65535)
        thickness = 0.3  # assume 300 mu thick

        # Initialise detector frame - dummy origin to place detector at the header
        # distance along the canonical beam direction. Dummy distance
        fast = matrix.col((1.0, 0.0, 0.0))
        slow = matrix.col((0.0, -1.0, 0.0))
        cntr = matrix.col((0.0, 0.0, -100.0))

        # shifts to go from the centre to the origin - outer pixels are 0.110 mm
        self._array_size = (512, 512)
        off_x = (self._array_size[0] / 2 - 2) * pixel_size[0]
        off_x += 2 * 0.11
        shift_x = -1.0 * fast * off_x
        off_y = (self._array_size[1] / 2 - 2) * pixel_size[1]
        off_y += 2 * 0.11
        shift_y = -1.0 * slow * off_y
        orig = cntr + shift_x + shift_y

        d = Detector()

        root = d.hierarchy()
        root.set_local_frame(fast.elems, slow.elems, orig.elems)

        self.coords = {}
        panel_idx = 0

        # set panel extent in pixel numbers and x, y mm shifts. Note that the
        # outer pixels are 0.110 mm in size. These are excluded from the panel
        # extents.
        pnl_data = []
        pnl_data.append(
            {
                "xmin": 1,
                "ymin": 1,
                "xmax": 255,
                "ymax": 255,
                "xmin_mm": 1 * 0.110,
                "ymin_mm": 1 * 0.110,
            }
        )
        pnl_data.append(
            {
                "xmin": 257,
                "ymin": 1,
                "xmax": 511,
                "ymax": 255,
                "xmin_mm": 3 * 0.110 + (511 - 257) * pixel_size[0],
                "ymin_mm": 1 * 0.110,
            }
        )
        pnl_data.append(
            {
                "xmin": 1,
                "ymin": 257,
                "xmax": 255,
                "ymax": 511,
                "xmin_mm": 1 * 0.110,
                "ymin_mm": 3 * 0.110 + (511 - 257) * pixel_size[1],
            }
        )
        pnl_data.append(
            {
                "xmin": 257,
                "ymin": 257,
                "xmax": 511,
                "ymax": 511,
                "xmin_mm": 3 * 0.110 + (511 - 257) * pixel_size[0],
                "ymin_mm": 3 * 0.110 + (511 - 257) * pixel_size[1],
            }
        )

        # redefine fast, slow for the local frame
        fast = matrix.col((1.0, 0.0, 0.0))
        slow = matrix.col((0.0, 1.0, 0.0))

        for ipanel, pd in enumerate(pnl_data):
            xmin = pd["xmin"]
            xmax = pd["xmax"]
            ymin = pd["ymin"]
            ymax = pd["ymax"]
            xmin_mm = pd["xmin_mm"]
            ymin_mm = pd["ymin_mm"]

            origin_panel = fast * xmin_mm + slow * ymin_mm

            panel_name = "Panel%d" % panel_idx
            panel_idx += 1

            p = d.add_panel()
            p.set_type("SENSOR_PAD")
            p.set_name(panel_name)
            p.set_raw_image_offset((xmin, ymin))
            p.set_image_size((xmax - xmin, ymax - ymin))
            p.set_trusted_range(trusted_range)
            p.set_pixel_size((pixel_size[0], pixel_size[1]))
            p.set_thickness(thickness)
            p.set_material("Si")
            # p.set_mu(mu)
            # p.set_px_mm_strategy(ParallaxCorrectedPxMmStrategy(mu, t0))
            p.set_local_frame(fast.elems, slow.elems, origin_panel.elems)
            p.set_raw_image_offset((xmin, ymin))
            self.coords[panel_name] = (xmin, ymin, xmax, ymax)

        return d

    def _goniometer(self):
        """Dummy goniometer, 'vertical' as the images are viewed. Not completely
        sure about the handedness yet"""

        return self._goniometer_factory.known_axis((0, 1, 0))

    def _beam(self):
        """Dummy beam, energy 200 keV"""

        wavelength = 0.02508
        return self._beam_factory.make_polarized_beam(
            sample_to_source=(0.0, 0.0, 1.0),
            wavelength=wavelength,
            polarization=(0, 1, 0),
            polarization_fraction=0.5,
            probe=Probe.electron,
        )


class FormatTIFFgeneric_Medipix512(_Medipix512, FormatTIFFgeneric):
    """Single page TIFF images from a 512x512 pixel Medipix detector. See
    _Medipix512 for details."""


class FormatMultiPageTIFF_Medipix512(_Medipix512, FormatMultiPageTIFFgeneric):
    """Multi-page TIFF images from a 512x512 pixel Medipix detector. See
    _Medipix512 for details."""


class _Medipix514:
    """Definitions for experimental TIFF images from a Medipix detector which
    have been converted to 16 bits, have 514*514 pixels and have geometry and
    flat field corrections applied.

    The header does not contain useful information about the geometry, therefore
    we will construct dummy objects and expect to override on import using
    site.phil.

    WARNING: this format is not very specific so an environment variable,
    MEDIPIX514_TIFF, must be set, otherwise this will pick up *any* TIFF file
    containing 514x514 pixel images.
    """

    check_environment = "MEDIPIX514_TIFF"
    image_shape = (514, 514)

    def _goniometer(self):
        """Dummy goniometer, 'vertical' as the images are viewed. Not completely
        sure about the handedness yet"""

        return self._goniometer_factory.known_axis((0, 1, 0))

    def _beam(self):
        """Dummy beam, energy 200 keV"""

        wavelength = 0.02508
        return self._beam_factory.make_polarized_beam(
            sample_to_source=(0.0, 0.0, 1.0),
            wavelength=wavelength,
            polarization=(0, 1, 0),
            polarization_fraction=0.5,
            probe=Probe.electron,
        )

    def _detector(self):
        """Dummy detector"""

        pixel_size = 0.055, 0.055
        image_size = (514, 514)
        dyn_range = 16
        trusted_range = (
            -1,
            2**dyn_range - 2,
        )  # use max of the dynamic range as a mask value
        beam_centre = [(p * i) / 2 for p, i in zip(pixel_size, image_size)]
        d = self._detector_factory.simple(
            "PAD", 2440, beam_centre, "+x", "-y", pixel_size, image_size, trusted_range
        )
        return d


class FormatTIFFgeneric_Medipix514(_Medipix514, FormatTIFFgeneric):
    """Single page TIFF images from a 514x514 pixel Medipix detector. See
    _Medipix514 for details."""


class FormatMultiPageTIFF_Medipix514(_Medipix514, FormatMultiPageTIFFgeneric):
    """Multi-page TIFF images from a 514x514 pixel Medipix detector. See
    _Medipix514 for details."""


class _Medipix516:
    """Definitions for experimental TIFF images from a Medipix detector which
    have been converted to 16 bits, have 516*516 pixels and have geometry and
    flat field corrections applied.

    The header does not contain useful information about the geometry, therefore
    we will construct dummy objects and expect to override on import using
    site.phil.

    WARNING: this format is not very specific so an environment variable,
    MEDIPIX516_TIFF, must be set, otherwise this will pick up *any* TIFF file
    containing 516x516 pixel images.
    """

    check_environment = "MEDIPIX516_TIFF"
    image_shape = (516, 516)

    def _goniometer(self):
        """Dummy goniometer, 'vertical' as the images are viewed. Not completely
        sure about the handedness yet"""

        return self._goniometer_factory.known_axis((0, 1, 0))

    def _beam(self):
        """Dummy beam, energy 200 keV"""

        wavelength = 0.02508
        return self._beam_factory.make_polarized_beam(
            sample_to_source=(0.0, 0.0, 1.0),
            wavelength=wavelength,
            polarization=(0, 1, 0),
            polarization_fraction=0.5,
            probe=Probe.electron,
        )

    def _detector(self):
        """Dummy detector"""

        pixel_size = 0.055, 0.055
        image_size = (516, 516)
        dyn_range = 16
        trusted_range = (
            -1,
            2**dyn_range - 2,
        )  # use max of the dynamic range as a mask value
        beam_centre = [(p * i) / 2 for p, i in zip(pixel_size, image_size)]
        d = self._detector_factory.simple(
            "PAD", 2440, beam_centre, "+x", "-y", pixel_size, image_size, trusted_range
        )
        return d


class FormatTIFFgeneric_Medipix516(_Medipix516, FormatTIFFgeneric):
    """Single page TIFF images from a 516x516 pixel Medipix detector. See
    _Medipix516 for details."""


class FormatMultiPageTIFF_Medipix516(_Medipix516, FormatMultiPageTIFFgeneric):
    """Multi-page TIFF images from a 516x516 pixel Medipix detector. See
    _Medipix516 for details."""


class _BlochwaveSim:
    """Definitions for headerless TIFF images produced by Tarik Drevon's
    Bloch wave simulation. Use environment variable BLOCHWAVE_TIFF to activate,
    and assumes 2048^2 pixels.
    """

    check_environment = "BLOCHWAVE_TIFF"
    image_shape = (2048, 2048)

    def _goniometer(self):
        return self._goniometer_factory.known_axis((1, 0, 0))

    def _beam(self):
        wavelength = 0.02508
        return self._beam_factory.make_polarized_beam(
            sample_to_source=(0.0, 0.0, 1.0),
            wavelength=wavelength,
            polarization=(0, 1, 0),
            polarization_fraction=0.5,
            probe=Probe.electron,
        )

    def _detector(self):
        pixel_size = 0.028, 0.028
        image_size = (2048, 2048)
        dyn_range = 16
        trusted_range = (-1, 2**dyn_range - 1)
        beam_centre = [(p * i) / 2 for p, i in zip(pixel_size, image_size)]
        d = self._detector_factory.simple(
            "PAD", 834, beam_centre, "+x", "-y", pixel_size, image_size, trusted_range
        )
        return d


class FormatTIFFgeneric_BlochwaveSim(_BlochwaveSim, FormatTIFFgeneric):
    """Single page TIFF images from a Bloch wave simulation. See _BlochwaveSim
    for details."""


class FormatMultiPageTIFF_BlochwaveSim(_BlochwaveSim, FormatMultiPageTIFFgeneric):
    """Multi-page TIFF images from a Bloch wave simulation. See _BlochwaveSim
    for details."""


class _UED:
    """Definitions for experimental TIFF images from a UED instrument. Most of
    this is probably incorrect. Use environment variable UED_TIFF to activate.
    """

    check_environment = "UED_TIFF"
    image_shape = (1300, 1340)

    def _beam(self):
        """Dummy beam, energy 200 keV"""

        wavelength = 0.02508
        return self._beam_factory.make_polarized_beam(
            sample_to_source=(0.0, 0.0, 1.0),
            wavelength=wavelength,
            polarization=(0, 1, 0),
            polarization_fraction=0.5,
            probe=Probe.electron,
        )

    def _detector(self):
        """Dummy detector"""

        pixel_size = 0.060, 0.060
        image_size = (1300, 1340)
        dyn_range = 20  # No idea what is correct
        trusted_range = (-1, 2**dyn_range - 1)
        beam_centre = [(p * i) / 2 for p, i in zip(pixel_size, image_size)]
        d = self._detector_factory.simple(
            "PAD", 2440, beam_centre, "+x", "-y", pixel_size, image_size, trusted_range
        )
        return d


class FormatTIFF_UED(_UED, FormatTIFFgeneric, FormatStill):
    """Single page TIFF images from a UED instrument. See _UED for details."""

    def __init__(self, image_file, **kwargs):
        FormatTIFFgeneric.__init__(self, image_file, **kwargs)
        FormatStill.__init__(self, image_file, **kwargs)

        return


class _UED_BNL:
    """Definitions for experimental TIFF images from a UED instrument at BNL:
    https://www.bnl.gov/atf/capabilities/ued.php.

    Set environment variable UED_BNL_TIFF to use.
    """

    check_environment = "UED_BNL_TIFF"
    image_shape = (512, 512)

    def _beam(self):
        """Dummy beam, energy 200 keV"""

        wavelength = 0.03569
        return self._beam_factory.make_polarized_beam(
            sample_to_source=(0.0, 0.0, 1.0),
            wavelength=wavelength,
            polarization=(0, 1, 0),
            polarization_fraction=0.5,
            probe=Probe.electron,
        )

    def _detector(self):
        """Dummy detector"""

        pixel_size = 0.016, 0.016
        image_size = (512, 512)
        dyn_range = 20  # No idea what is correct
        trusted_range = (-1, 2**dyn_range - 1)
        beam_centre = [(p * i) / 2 for p, i in zip(pixel_size, image_size)]
        d = self._detector_factory.simple(
            "CCD", 3480, beam_centre, "+x", "-y", pixel_size, image_size, trusted_range
        )
        return d


class FormatTIFF_UED_BNL(_UED_BNL, FormatTIFFgeneric, FormatStill):
    """Single page TIFF images from the BNL UED instrument. See _UED_BNL for
    details."""

    def __init__(self, image_file, **kwargs):
        FormatTIFFgeneric.__init__(self, image_file, **kwargs)
        FormatStill.__init__(self, image_file, **kwargs)

        return


class _GatanK3:
    """Definitions for experimental TIFF images from a Gatan K3 detector.

    WARNING: this format is not very specific so an environment variable,
    GATANK3_TIFF, must be set, otherwise this will pick up *any* TIFF file
    containing 1500x1500 pixel images.
    """

    check_environment = "GATANK3_TIFF"
    image_shape = (1500, 1500)

    def _goniometer(self):
        """Dummy goniometer, 'vertical' as the images are viewed. Not completely
        sure about the handedness yet"""

        return self._goniometer_factory.known_axis((0, 1, 0))

    def _beam(self):
        """Dummy beam, energy 200 keV"""

        wavelength = 0.02508
        return self._beam_factory.make_polarized_beam(
            sample_to_source=(0.0, 0.0, 1.0),
            wavelength=wavelength,
            polarization=(0, 1, 0),
            polarization_fraction=0.5,
            probe=Probe.electron,
        )

    def _detector(self):
        """Dummy detector"""

        pixel_size = 0.005, 0.005
        image_size = (1500, 1500)
        dyn_range = 20
        trusted_range = (0, 2**dyn_range - 1)
        beam_centre = [(p * i) / 2 for p, i in zip(pixel_size, image_size)]
        d = self._detector_factory.simple(
            "PAD", 2440, beam_centre, "+x", "-y", pixel_size, image_size, trusted_range
        )
        return d


class FormatTIFFgeneric_GatanK3(_GatanK3, FormatTIFFgeneric):
    """Single page TIFF images from a Gatan K3 detector. See _GatanK3 for
    details."""


class FormatMultiPageTIFF_GatanK3(_GatanK3, FormatMultiPageTIFFgeneric):
    """Multi-page TIFF images from a Gatan K3 detector. See _GatanK3 for
    details."""


class _TVIPS4096:
    """Definitions for TIFF images from a TVIPS camera with 4096x4096 pixels,
    taken from FormatTIFFMultipage.py by Takanori Nakane. The dummy models
    describe a 300 keV microscope with the detector at 700 mm.

    WARNING: this format is not very specific so an environment variable,
    TVIPS4096_TIFF, must be set, otherwise this will pick up *any* TIFF file
    containing 4096x4096 pixel images.
    """

    check_environment = "TVIPS4096_TIFF"
    image_shape = (4096, 4096)

    def _goniometer(self):
        """Dummy goniometer, 'vertical' as the images are viewed. The handedness
        of the rotation must be confirmed for each scope."""

        return self._goniometer_factory.known_axis((0, -1, 0))

    def _beam(self):
        """Dummy beam, energy 300 keV"""

        wavelength = 0.019676
        return self._beam_factory.make_polarized_beam(
            sample_to_source=(0.0, 0.0, 1.0),
            wavelength=wavelength,
            polarization=(0, 1, 0),
            polarization_fraction=0.5,
            probe=Probe.electron,
        )

    def _detector(self):
        """Dummy detector at 70 cm"""

        pixel_size = 0.155, 0.155
        image_size = (4096, 4096)
        trusted_range = (-1, 65535)
        beam_centre = [(p * i) / 2 for p, i in zip(pixel_size, image_size)]
        d = self._detector_factory.simple(
            "PAD", 700, beam_centre, "+x", "-y", pixel_size, image_size, trusted_range
        )
        return d


class FormatTIFFgeneric_TVIPS4096(_TVIPS4096, FormatTIFFgeneric):
    """Single page TIFF images from a 4096x4096 pixel TVIPS camera. See
    _TVIPS4096 for details."""


class FormatMultiPageTIFF_TVIPS4096(_TVIPS4096, FormatMultiPageTIFFgeneric):
    """Multi-page TIFF images from a 4096x4096 pixel TVIPS camera. See
    _TVIPS4096 for details."""


class _TVIPS2048(_TVIPS4096):
    """Definitions for TIFF images from a TVIPS camera read out with 2x2
    binning, giving 2048x2048 pixels. See _TVIPS4096 for the provenance of the
    dummy models.

    WARNING: this format is not very specific so an environment variable,
    TVIPS2048_TIFF, must be set, otherwise this will pick up *any* TIFF file
    containing 2048x2048 pixel images.
    """

    check_environment = "TVIPS2048_TIFF"
    image_shape = (2048, 2048)

    def _detector(self):
        """Dummy detector at 70 cm"""

        pixel_size = 0.310, 0.310
        image_size = (2048, 2048)
        trusted_range = (-1, 65535)
        beam_centre = [(p * i) / 2 for p, i in zip(pixel_size, image_size)]
        d = self._detector_factory.simple(
            "PAD", 700, beam_centre, "+x", "-y", pixel_size, image_size, trusted_range
        )
        return d


class FormatTIFFgeneric_TVIPS2048(_TVIPS2048, FormatTIFFgeneric):
    """Single page TIFF images from a 2x2 binned TVIPS camera. See _TVIPS2048
    for details."""


class FormatMultiPageTIFF_TVIPS2048(_TVIPS2048, FormatMultiPageTIFFgeneric):
    """Multi-page TIFF images from a 2x2 binned TVIPS camera. See _TVIPS2048
    for details."""


class _GatanK3Counting(_TVIPS4096):
    """Definitions for TIFF images from a Gatan K3 detector in counting mode,
    with 5760x4092 pixels, taken from FormatTIFFMultipage.py by Takanori
    Nakane. See _TVIPS4096 for the provenance of the dummy models.

    WARNING: this format is not very specific so an environment variable,
    GATANK3COUNTING_TIFF, must be set, otherwise this will pick up *any* TIFF
    file containing 5760x4092 pixel images.
    """

    check_environment = "GATANK3COUNTING_TIFF"
    image_shape = (4092, 5760)  # (slow, fast)

    def _detector(self):
        """Dummy detector at 70 cm"""

        pixel_size = 0.005, 0.005
        image_size = (5760, 4092)  # (fast, slow)
        trusted_range = (-1, 65535)
        beam_centre = [(p * i) / 2 for p, i in zip(pixel_size, image_size)]
        d = self._detector_factory.simple(
            "PAD", 700, beam_centre, "+x", "-y", pixel_size, image_size, trusted_range
        )
        return d


class FormatTIFFgeneric_GatanK3Counting(_GatanK3Counting, FormatTIFFgeneric):
    """Single page TIFF images from a Gatan K3 detector in counting mode. See
    _GatanK3Counting for details."""


class FormatMultiPageTIFF_GatanK3Counting(_GatanK3Counting, FormatMultiPageTIFFgeneric):
    """Multi-page TIFF images from a Gatan K3 detector in counting mode. See
    _GatanK3Counting for details."""
