"""Dynamic Snake Convolution, adapted from Yaolei Qi (MIT, see THIRD_PARTY.md)."""
import torch
from torch import nn

class DSConv(nn.Module):

    def __init__(self, in_ch, out_ch, kernel_size, extend_scope, morph,
                 if_offset, device):
        """
        The Dynamic Snake Convolution
        :param in_ch: input channel
        :param out_ch: output channel
        :param kernel_size: the size of kernel
        :param extend_scope: the range to expand (default 1 for this method)
        :param morph: the morphology of the convolution kernel is mainly divided into two types
                        along the x-axis (0) and the y-axis (1) (see the paper for details)
        :param if_offset: whether deformation is required, if it is False, it is the standard convolution kernel
        :param device: set on gpu
        """
        super(DSConv, self).__init__()
        # use the <offset_conv> to learn the deformable offset
        self.offset_conv = nn.Conv2d(in_ch, 2 * kernel_size, 3, padding=1)
        self.bn = nn.BatchNorm2d(2 * kernel_size)
        self.kernel_size = kernel_size

        # two types of the DSConv (along x-axis and y-axis)
        self.dsc_conv_x = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=(kernel_size, 1),
            stride=(kernel_size, 1),
            padding=0,
        )
        self.dsc_conv_y = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=(1, kernel_size),
            stride=(1, kernel_size),
            padding=0,
        )

        self.gn = nn.GroupNorm(out_ch // 4, out_ch)
        self.relu = nn.ReLU(inplace=True)

        self.extend_scope = extend_scope
        self.morph = morph
        self.if_offset = if_offset
        self.device = device

class DSC(object):

    def __init__(self, input_shape, kernel_size, extend_scope, morph, device):
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError('DSConv requires a positive odd kernel_size')
        self.num_points = kernel_size
        self.width = input_shape[2]
        self.height = input_shape[3]
        self.morph = morph
        self.device = device
        self.extend_scope = extend_scope  # offset (-1 ~ 1) * extend_scope

        # define feature map shape
        """
        B: Batch size  C: Channel  W: Width  H: Height
        """
        self.num_batch = input_shape[0]
        self.num_channels = input_shape[1]

    """
    input: offset [B,2*K,W,H]  K: Kernel size (2*K: 2D image, deformation contains <x_offset> and <y_offset>)
    output_x: [B,1,W,K*H]   coordinate map
    output_y: [B,1,K*W,H]   coordinate map
    """

    def _coordinate_map_3D(self, offset, if_offset):
        # offset
        y_offset, x_offset = torch.split(offset, self.num_points, dim=1)

        y_center = torch.arange(0, self.width).repeat([self.height])
        y_center = y_center.reshape(self.height, self.width)
        y_center = y_center.permute(1, 0)
        y_center = y_center.reshape([-1, self.width, self.height])
        y_center = y_center.repeat([self.num_points, 1, 1]).float()
        y_center = y_center.unsqueeze(0)

        x_center = torch.arange(0, self.height).repeat([self.width])
        x_center = x_center.reshape(self.width, self.height)
        x_center = x_center.permute(0, 1)
        x_center = x_center.reshape([-1, self.width, self.height])
        x_center = x_center.repeat([self.num_points, 1, 1]).float()
        x_center = x_center.unsqueeze(0)

        if self.morph == 0:
            """
            Initialize the kernel and flatten the kernel
                y: only need 0
                x: -num_points//2 ~ num_points//2 (Determined by the kernel size)
            """
            y = torch.linspace(0, 0, 1)
            x = torch.linspace(
                -int(self.num_points // 2),
                int(self.num_points // 2),
                int(self.num_points),
            )

            y, x = torch.meshgrid(y, x, indexing="ij")
            y_spread = y.reshape(-1, 1)
            x_spread = x.reshape(-1, 1)

            y_grid = y_spread.repeat([1, self.width * self.height])
            y_grid = y_grid.reshape([self.num_points, self.width, self.height])
            y_grid = y_grid.unsqueeze(0)  # [B*K*K, W,H]

            x_grid = x_spread.repeat([1, self.width * self.height])
            x_grid = x_grid.reshape([self.num_points, self.width, self.height])
            x_grid = x_grid.unsqueeze(0)  # [B*K*K, W,H]

            y_new = y_center + y_grid
            x_new = x_center + x_grid

            y_new = y_new.repeat(self.num_batch, 1, 1, 1).to(self.device)
            x_new = x_new.repeat(self.num_batch, 1, 1, 1).to(self.device)

            y_offset_new = y_offset.detach().clone()

            if if_offset:
                y_offset = y_offset.permute(1, 0, 2, 3)
                y_offset_new = y_offset_new.permute(1, 0, 2, 3)
                center = int(self.num_points // 2)

                # The center position remains unchanged and the rest of the positions begin to swing
                # This part is quite simple. The main idea is that "offset is an iterative process"
                y_offset_new[center] = 0
                for index in range(1, center + 1):
                    y_offset_new[center + index] = (y_offset_new[center + index - 1] + y_offset[center + index])
                    y_offset_new[center - index] = (y_offset_new[center - index + 1] + y_offset[center - index])
                y_offset_new = y_offset_new.permute(1, 0, 2, 3).to(self.device)
                y_new = y_new.add(y_offset_new.mul(self.extend_scope))

            y_new = y_new.reshape(
                [self.num_batch, self.num_points, 1, self.width, self.height])
            y_new = y_new.permute(0, 3, 1, 4, 2)
            y_new = y_new.reshape([
                self.num_batch, self.num_points * self.width, 1 * self.height
            ])
            x_new = x_new.reshape(
                [self.num_batch, self.num_points, 1, self.width, self.height])
            x_new = x_new.permute(0, 3, 1, 4, 2)
            x_new = x_new.reshape([
                self.num_batch, self.num_points * self.width, 1 * self.height
            ])
            return y_new, x_new

        else:
            """
            Initialize the kernel and flatten the kernel
                y: -num_points//2 ~ num_points//2 (Determined by the kernel size)
                x: only need 0
            """
            y = torch.linspace(
                -int(self.num_points // 2),
                int(self.num_points // 2),
                int(self.num_points),
            )
            x = torch.linspace(0, 0, 1)

            y, x = torch.meshgrid(y, x, indexing="ij")
            y_spread = y.reshape(-1, 1)
            x_spread = x.reshape(-1, 1)

            y_grid = y_spread.repeat([1, self.width * self.height])
            y_grid = y_grid.reshape([self.num_points, self.width, self.height])
            y_grid = y_grid.unsqueeze(0)

            x_grid = x_spread.repeat([1, self.width * self.height])
            x_grid = x_grid.reshape([self.num_points, self.width, self.height])
            x_grid = x_grid.unsqueeze(0)

            y_new = y_center + y_grid
            x_new = x_center + x_grid

            y_new = y_new.repeat(self.num_batch, 1, 1, 1)
            x_new = x_new.repeat(self.num_batch, 1, 1, 1)

            y_new = y_new.to(self.device)
            x_new = x_new.to(self.device)
            x_offset_new = x_offset.detach().clone()

            if if_offset:
                x_offset = x_offset.permute(1, 0, 2, 3)
                x_offset_new = x_offset_new.permute(1, 0, 2, 3)
                center = int(self.num_points // 2)
                x_offset_new[center] = 0
                for index in range(1, center + 1):
                    x_offset_new[center + index] = (x_offset_new[center + index - 1] + x_offset[center + index])
                    x_offset_new[center - index] = (x_offset_new[center - index + 1] + x_offset[center - index])
                x_offset_new = x_offset_new.permute(1, 0, 2, 3).to(self.device)
                x_new = x_new.add(x_offset_new.mul(self.extend_scope))

            # Vertical snakes: put the K taps of each (row, column) next to each other.
            y_new = y_new.permute(0, 2, 3, 1).reshape(
                self.num_batch, self.width, self.height * self.num_points)
            x_new = x_new.permute(0, 2, 3, 1).reshape(
                self.num_batch, self.width, self.height * self.num_points)
            return y_new, x_new

    """
    input: input feature map [N,C,D,W,H]；coordinate map [N,K*D,K*W,K*H] 
    output: [N,1,K*D,K*W,K*H]  deformed feature map
    """

    def _bilinear_interpolate_3D(self, input_feature, y, x):
        # A power-of-two normalization canvas represents integer pixel centers
        # exactly. Otherwise a round-trip can pick the opposite derivative at
        # an integer knot, especially when the learned offset is zero.
        height, width = input_feature.shape[-2:]
        canvas_h = 1 << (height - 1).bit_length()
        canvas_w = 1 << (width - 1).bit_length()
        dtype = torch.promote_types(input_feature.dtype, torch.float32)
        with torch.autocast(device_type=input_feature.device.type, enabled=False):
            source = input_feature.to(dtype)
            if (canvas_h, canvas_w) != (height, width):
                source = nn.functional.pad(source, (0, canvas_w - width, 0, canvas_h - height))
            def normalize(pixel, size):
                pixel = pixel.float().to(dtype)
                coord = (2 * pixel + 1) / size - 1
                # Roundoff can lift a point just below a knot onto that knot.
                # Stay in its original bilinear cell to preserve its one-sided
                # derivative. Both branches have the same normalization slope.
                decoded = ((coord + 1) * size - 1) * 0.5
                crossed = decoded.floor() > pixel.floor()
                return torch.where(crossed, coord - torch.finfo(dtype).eps, coord)

            gx = normalize(x, canvas_w)
            gy = normalize(y, canvas_h)
            grid = torch.stack((gx, gy), dim=-1)
            return nn.functional.grid_sample(source, grid, mode="bilinear",
                                             padding_mode="zeros", align_corners=False)


MODES = {
    "constant_1.0": ("constant", 1.0),
    "constant_0.5": ("constant", 0.5),
    "constant_1.5": ("constant", 1.5),
    "row_increasing": ("row_increasing", None),
    "row_decreasing": ("row_decreasing", None),
}


class PerspectiveDSConv(DSConv):
    """Drop-in DSConv with an optional main-axis perspective spacing."""

    def __init__(self, in_ch, out_ch, kernel_size, extend_scope, morph,
                 if_offset, device, mode="constant_1.0"):
        if mode not in MODES:
            raise ValueError(f"unknown perspective mode: {mode}")
        super().__init__(in_ch, out_ch, kernel_size, extend_scope, morph,
                         if_offset, device)
        self.mode = mode
        self._kind, self._constant = MODES[mode]

    def _scale(self, rows, height):
        """Scale for each centre row; rows is [B,H,W] in pixel units."""
        rows = rows.detach()
        if height <= 1:
            u = torch.full_like(rows, 0.5)
        else:
            u = rows / float(height - 1)
        if self._kind == "constant":
            return torch.full_like(rows, float(self._constant))
        if self._kind == "row_increasing":
            return 0.5 + u
        if self._kind == "row_decreasing":
            return 1.5 - u
        raise RuntimeError(self._kind)

    def perspective_coordinates(self, y, x, dsc, force_scale=False):
        """Apply the row-dependent spacing to the original coordinate maps.

        y/x are the exact outputs of DSC._coordinate_map_3D.  The centre row
        coordinate is extracted from the centre tap, so the same scale is used
        for all K taps of one centre.  Perpendicular coordinates are untouched.
        force_scale is only for the degenerate d=1 branch test; the formal P0
        path still returns the exact original tensors.
        """
        if self.mode == "constant_1.0" and not force_scale:
            return y, x
        k = int(dsc.num_points)
        centre = k // 2
        height = int(dsc.width)       # input_shape[2] = H
        width = int(dsc.height)       # input_shape[3] = W
        batch = int(dsc.num_batch)
        if dsc.morph == 0:
            yv = y.reshape(batch, height, k, width)
            xv = x.reshape(batch, height, k, width)
            cy = yv[:, :, centre, :]
            cx = xv[:, :, centre, :]
            scale = self._scale(cy, height).unsqueeze(2)          # [B,H,1,W]
            xv = cx.unsqueeze(2) + (xv - cx.unsqueeze(2)) * scale
            return yv.reshape(batch, height * k, width), xv.reshape(batch, height * k, width)
        # Original morph1 layout is [B,H,W*K], flattened as W then K.
        # Restore [B,H,W,K], not the morph0 [B,H,K,W] layout.
        yv = y.reshape(batch, height, width, k)
        cy = yv[:, :, :, centre]                                  # [B,H,W]
        scale = self._scale(cy, height).unsqueeze(-1)              # [B,H,W,1]
        yv = cy.unsqueeze(-1) + (yv - cy.unsqueeze(-1)) * scale
        return yv.reshape(batch, height, width * k), x

    def forward(self, f):
        offset = self.offset_conv(f)
        offset = self.bn(offset)
        offset = torch.tanh(offset)
        dsc = DSC(f.shape, self.kernel_size, self.extend_scope, self.morph,
                  f.device)
        y, x = dsc._coordinate_map_3D(offset, self.if_offset)
        y, x = self.perspective_coordinates(y, x, dsc)
        deformed = dsc._bilinear_interpolate_3D(f, y, x)
        if self.morph == 0:
            out = self.dsc_conv_x(deformed)
        else:
            out = self.dsc_conv_y(deformed)
        out = self.gn(out)
        return self.relu(out)


class PAXYZParallel(nn.Module):
    """Concat(F_Z, F_X, F_Y) -> 1x1 fuse."""

    def __init__(self, channels=256, kernel_size=9, extend_scope=1, device="cuda",
                 x_mode="constant_1.0", y_mode="constant_1.0",
                 z_dilation=1, z_padding=1):
        super().__init__()
        self.plain = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=z_padding, dilation=z_dilation),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.x = PerspectiveDSConv(channels, channels, kernel_size, extend_scope,
                                   0, True, device, x_mode)
        self.y = PerspectiveDSConv(channels, channels, kernel_size, extend_scope,
                                   1, True, device, y_mode)
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.x_mode = x_mode
        self.y_mode = y_mode
        self.z_dilation = int(z_dilation)
        self.z_padding = int(z_padding)

    def branches(self, x):
        return self.plain(x), self.x(x), self.y(x)

    def forward(self, x):
        fz, fx, fy = self.branches(x)
        return self.fuse(torch.cat((fz, fx, fy), dim=1))
