"""
Studio-quality bar chart race renderer.

Produces broadcast-quality video by:
- Rendering each frame as a high-DPI matplotlib figure saved to PNG
- Applying easing functions for smooth, professional motion
- Piping frames directly to ffmpeg with professional encoding presets
- Supporting 1080p/4K output at 60fps with ProRes or H.265 codecs

Usage:
    import bar_chart_race as bcr
    df = bcr.load_dataset('covid19')
    bcr.bar_chart_race_studio(df, 'output.mp4', n_bars=10, preset='broadcast')
"""

import subprocess
import shutil
import warnings
from io import BytesIO

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.colors import Colormap

from ._utils import prepare_wide_data
from ._easing import apply_easing, get_easing_func, EASING_FUNCTIONS


# --- Encoding presets ---

ENCODING_PRESETS = {
    'web': {
        'description': '1080p H.264 optimized for web playback',
        'width': 1920,
        'height': 1080,
        'fps': 60,
        'codec_args': [
            '-c:v', 'libx264',
            '-preset', 'slow',
            '-crf', '18',
            '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart',
        ],
        'extension': '.mp4',
    },
    'broadcast': {
        'description': '1080p ProRes 422 HQ for editing and broadcast',
        'width': 1920,
        'height': 1080,
        'fps': 60,
        'codec_args': [
            '-c:v', 'prores_ks',
            '-profile:v', '3',
            '-pix_fmt', 'yuv422p10le',
        ],
        'extension': '.mov',
    },
    '4k': {
        'description': '4K H.265 for maximum quality',
        'width': 3840,
        'height': 2160,
        'fps': 60,
        'codec_args': [
            '-c:v', 'libx265',
            '-preset', 'slow',
            '-crf', '16',
            '-pix_fmt', 'yuv420p',
            '-tag:v', 'hvc1',
        ],
        'extension': '.mp4',
    },
    'social': {
        'description': '1080x1080 square for Instagram/TikTok',
        'width': 1080,
        'height': 1080,
        'fps': 30,
        'codec_args': [
            '-c:v', 'libx264',
            '-preset', 'slow',
            '-crf', '20',
            '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart',
        ],
        'extension': '.mp4',
    },
    'gif_hd': {
        'description': 'High-quality GIF (720p, optimized palette)',
        'width': 1280,
        'height': 720,
        'fps': 30,
        'codec_args': None,  # Handled specially for GIF
        'extension': '.gif',
    },
}


class _StudioBarChartRace:
    """High-quality bar chart race renderer using direct ffmpeg piping."""

    def __init__(self, df, filename, orientation='h', sort='desc', n_bars=None,
                 fixed_order=False, fixed_max=False, steps_per_period=30,
                 period_length=500, end_period_pause=0, interpolate_period=False,
                 period_label=True, period_template=None, period_summary_func=None,
                 perpendicular_bar_func=None, colors=None, title=None,
                 bar_size=0.85, bar_textposition='outside',
                 bar_texttemplate='{x:,.0f}', bar_label_font=None,
                 tick_label_font=None, tick_template='{x:,.0f}',
                 shared_fontdict=None, scale='linear', bar_kwargs=None,
                 filter_column_colors=False,
                 # Studio-specific parameters
                 preset='web', easing='ease_in_out_cubic',
                 bg_color='#ffffff', bar_edge_color='#ffffff',
                 bar_edge_width=1.5, bar_alpha=0.92,
                 grid_color='#e8e8e8', grid_alpha=0.6,
                 font_family=None, title_size=28, period_label_size=48,
                 bar_label_size=14, tick_label_size=13,
                 custom_ffmpeg_args=None, dpi_override=None,
                 fps_override=None, width_override=None, height_override=None):

        self.filename = filename
        self.orientation = orientation
        self.sort = sort
        self.n_bars = n_bars or df.shape[1]
        self.fixed_order = fixed_order
        self.fixed_max = fixed_max
        self.steps_per_period = steps_per_period
        self.period_length = period_length
        self.end_period_pause = end_period_pause
        self.interpolate_period = interpolate_period
        self.period_label = period_label
        self.period_template = period_template
        self.period_summary_func = period_summary_func
        self.perpendicular_bar_func = perpendicular_bar_func
        self.title = title
        self.bar_size = bar_size
        self.bar_textposition = bar_textposition
        self.bar_texttemplate = bar_texttemplate
        self.scale = scale
        self.filter_column_colors = filter_column_colors
        self.easing = easing

        # Visual style
        self.bg_color = bg_color
        self.bar_edge_color = bar_edge_color
        self.bar_edge_width = bar_edge_width
        self.bar_alpha = bar_alpha
        self.grid_color = grid_color
        self.grid_alpha = grid_alpha
        self.font_family = font_family

        # Get preset config
        if preset not in ENCODING_PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Available: {list(ENCODING_PRESETS.keys())}")
        self.preset_config = ENCODING_PRESETS[preset].copy()

        # Apply overrides
        self.width = width_override or self.preset_config['width']
        self.height = height_override or self.preset_config['height']
        self.fps = fps_override or self.preset_config['fps']
        self.custom_ffmpeg_args = custom_ffmpeg_args

        # Calculate DPI from target resolution
        # Use 16:9 figure proportions, then compute DPI to match pixel target
        if self.orientation == 'h':
            fig_w, fig_h = 16, 9
        else:
            fig_w, fig_h = 10, 14
        self.fig_width = fig_w
        self.fig_height = fig_h
        self.dpi = dpi_override or max(self.width / fig_w, self.height / fig_h)

        # Font sizes (scaled for resolution)
        scale_factor = self.height / 1080
        self.title_size = title_size * scale_factor
        self.period_label_size = period_label_size * scale_factor
        self.bar_label_size = bar_label_size * scale_factor if bar_label_font is None else (
            bar_label_font if isinstance(bar_label_font, (int, float)) else bar_label_font.get('size', bar_label_size * scale_factor)
        )
        self.tick_label_size = tick_label_size * scale_factor if tick_label_font is None else (
            tick_label_font if isinstance(tick_label_font, (int, float)) else tick_label_font.get('size', tick_label_size * scale_factor)
        )
        self._bar_label_font_extra = bar_label_font if isinstance(bar_label_font, dict) else {}
        self._tick_label_font_extra = tick_label_font if isinstance(tick_label_font, dict) else {}

        # Tick template
        if isinstance(tick_template, str):
            self.tick_formatter = ticker.StrMethodFormatter(tick_template)
        elif callable(tick_template):
            self.tick_formatter = ticker.FuncFormatter(tick_template)
        else:
            self.tick_formatter = None

        # Prepare data with easing
        self.df_values, self.df_ranks = self._prepare_data(df)
        self.str_index = self.df_values.index.astype('str')
        self.bar_colors = self._get_bar_colors(colors)

        # Shared font
        self._shared_fontdict = shared_fontdict or {}

        # Bar kwargs
        self.bar_kwargs = bar_kwargs or {}

    def _prepare_data(self, df):
        if self.fixed_order is True:
            last_values = df.iloc[-1].sort_values(ascending=False)
            cols = last_values.iloc[:self.n_bars].index
            df = df[cols]
        elif isinstance(self.fixed_order, list):
            cols = self.fixed_order
            df = df[cols]
            self.n_bars = min(len(cols), self.n_bars)

        compute_ranks = self.fixed_order is False
        dfs = prepare_wide_data(df, self.orientation, self.sort, self.n_bars,
                                self.interpolate_period, self.steps_per_period, compute_ranks)
        if isinstance(dfs, tuple):
            df_values, df_ranks = dfs
        else:
            df_values = dfs

        if self.fixed_order:
            n = df_values.shape[1] + 1
            m = df_values.shape[0]
            rank_row = np.arange(1, n)
            if (self.sort == 'desc' and self.orientation == 'h') or \
               (self.sort == 'asc' and self.orientation == 'v'):
                rank_row = rank_row[::-1]
            ranks_arr = np.repeat(rank_row.reshape(1, -1), m, axis=0)
            df_ranks = pd.DataFrame(data=ranks_arr, columns=cols)
        else:
            # Apply easing to interpolated data
            df_values, df_ranks = apply_easing(
                df_values, df_ranks, self.steps_per_period, self.easing
            )

        return df_values, df_ranks

    def _get_bar_colors(self, colors):
        if colors is None:
            colors = 'dark12'
            if self.df_values.shape[1] > 10:
                colors = 'dark24'

        if isinstance(colors, str):
            from ._colormaps import colormaps
            try:
                bar_colors = colormaps[colors.lower()]
            except KeyError:
                raise KeyError(f'Colormap {colors} does not exist.')
        elif isinstance(colors, Colormap):
            bar_colors = colors(range(colors.N)).tolist()
        elif isinstance(colors, (list, tuple)):
            bar_colors = list(colors)
        elif hasattr(colors, 'tolist'):
            bar_colors = colors.tolist()
        else:
            raise TypeError('`colors` must be a string, colormap, list, or tuple')

        n = len(bar_colors)
        if self.df_values.shape[1] > n:
            bar_colors = bar_colors * (self.df_values.shape[1] // n + 1)
        return np.array(bar_colors[:self.df_values.shape[1]])

    def _get_bar_info(self, i):
        bar_location = self.df_ranks.iloc[i].values
        top_filt = (bar_location > 0) & (bar_location < self.n_bars + 1)
        bar_location = bar_location[top_filt]
        bar_length = self.df_values.iloc[i].values[top_filt]
        cols = self.df_values.columns[top_filt]
        colors = self.bar_colors[top_filt]
        return bar_location, bar_length, cols, colors

    def _setup_style(self):
        """Configure matplotlib for studio rendering."""
        if self.font_family:
            plt.rcParams['font.family'] = self.font_family
        for k, v in self._shared_fontdict.items():
            if k == 'color':
                plt.rcParams['text.color'] = v
                plt.rcParams['xtick.color'] = v
                plt.rcParams['ytick.color'] = v
            elif k not in ('fontsize', 'size'):
                if k in ('family', 'cursive', 'fantasy', 'monospace', 'sans-serif', 'serif'):
                    if isinstance(v, str):
                        v = [v]
                try:
                    plt.rcParams[f'font.{k}'] = v
                except KeyError:
                    pass

    def _render_frame(self, i):
        """Render a single frame and return PNG bytes."""
        fig = plt.Figure(figsize=(self.fig_width, self.fig_height), dpi=self.dpi,
                         facecolor=self.bg_color)
        ax = fig.add_subplot(111)
        ax.set_facecolor(self.bg_color)

        # Get bar data
        bar_location, bar_length, cols, colors = self._get_bar_info(i)

        # Plot bars
        bar_kw = {
            'alpha': self.bar_alpha,
            'ec': self.bar_edge_color,
            'lw': self.bar_edge_width,
            **self.bar_kwargs,
        }

        if self.orientation == 'h':
            bar_kw['height'] = self.bar_size
            bars = ax.barh(bar_location, bar_length, tick_label=cols,
                           color=colors, **bar_kw)
        else:
            bar_kw['width'] = self.bar_size
            bars = ax.bar(bar_location, bar_length, tick_label=cols,
                          color=colors, **bar_kw)

        # Style axes
        value_axis = ax.xaxis if self.orientation == 'h' else ax.yaxis
        value_axis.grid(True, color=self.grid_color, alpha=self.grid_alpha, linewidth=0.8)
        if self.tick_formatter:
            value_axis.set_major_formatter(self.tick_formatter)

        ax.tick_params(labelsize=self.tick_label_size, length=0, pad=6)
        ax.minorticks_off()
        ax.set_axisbelow(True)

        for spine in ax.spines.values():
            spine.set_visible(False)

        limit = (0.2, self.n_bars + 0.8)
        if self.orientation == 'h':
            ax.set_ylim(limit)
            ax.set_xscale(self.scale)
            ax.set_yticklabels(ax.get_yticklabels(), fontsize=self.tick_label_size,
                               ha='right', **{k: v for k, v in self._tick_label_font_extra.items() if k != 'size'})
        else:
            ax.set_xlim(limit)
            ax.set_yscale(self.scale)
            ax.tick_params(axis='x', labelrotation=30)

        # Fixed max
        if self.fixed_max:
            max_val = self.df_values.max().max()
            if self.orientation == 'h':
                ax.set_xlim(right=max_val * 1.15)
            else:
                ax.set_ylim(top=max_val * 1.15)

        # Bar text labels
        if self.bar_textposition:
            delta = 0.01 if self.bar_textposition == 'outside' else -0.01
            if self.orientation == 'h':
                font_kw = {'rotation': 0, 'va': 'center',
                            'ha': 'left' if self.bar_textposition == 'outside' else 'right'}
            else:
                font_kw = {'rotation': 90, 'ha': 'center',
                            'va': 'bottom' if self.bar_textposition == 'outside' else 'top'}
            font_kw['fontsize'] = self.bar_label_size
            font_kw.update({k: v for k, v in self._bar_label_font_extra.items() if k != 'size'})

            for bl, bv in zip(bar_location, bar_length):
                if self.orientation == 'h':
                    xtext, ytext = ax.transLimits.transform((bv, bl))
                    xtext += delta
                    val = bv
                else:
                    xtext, ytext = ax.transLimits.transform((bl, bv))
                    ytext += delta
                    val = bv

                if callable(self.bar_texttemplate):
                    text = self.bar_texttemplate(val)
                else:
                    text = self.bar_texttemplate.format(x=val)

                xtext, ytext = ax.transLimits.inverted().transform((xtext, ytext))
                ax.text(xtext, ytext, text, clip_on=True, **font_kw)

            # Expand axis for outside labels
            if self.bar_textposition == 'outside' and not self.fixed_max:
                if bar_length.size > 0:
                    max_bar = bar_length.max()
                    if self.orientation == 'h':
                        ax.set_xlim(right=max_bar * 1.18)
                    else:
                        ax.set_ylim(top=max_bar * 1.18)

        # Title
        if self.title:
            title_text = self.title if isinstance(self.title, str) else self.title.get('label', '')
            title_kwargs = self.title if isinstance(self.title, dict) else {'label': self.title}
            title_kwargs.setdefault('fontsize', self.title_size)
            title_kwargs.setdefault('fontweight', 'bold')
            title_kwargs.setdefault('pad', 20)
            ax.set_title(**title_kwargs)

        # Period label
        if self.period_label is not False and self.period_label is not None:
            if self.period_template:
                idx_val = self.df_values.index[i]
                if self.df_values.index.dtype.kind == 'M':
                    s = idx_val.strftime(self.period_template)
                else:
                    s = self.period_template.format(x=idx_val)
            else:
                s = self.str_index[i]

            # Position
            if isinstance(self.period_label, dict):
                pl = self.period_label.copy()
                pl.setdefault('size', self.period_label_size)
            else:
                pl = {'size': self.period_label_size}
                if self.orientation == 'h':
                    pl['x'] = 0.95
                    pl['y'] = 0.15 if self.sort == 'desc' else 0.85
                    pl['ha'] = 'right'
                    pl['va'] = 'center'
                else:
                    pl['x'] = 0.95 if self.sort == 'desc' else 0.05
                    pl['y'] = 0.85
                    pl['ha'] = 'right' if self.sort == 'desc' else 'left'
                    pl['va'] = 'center'

            ax.text(s=s, transform=ax.transAxes, alpha=0.25,
                    fontweight='bold', **pl)

        # Period summary
        if self.period_summary_func:
            values = self.df_values.iloc[i]
            ranks = self.df_ranks.iloc[i]
            text_dict = self.period_summary_func(values, ranks)
            ax.text(transform=ax.transAxes, **text_dict)

        # Perpendicular bar
        if self.perpendicular_bar_func:
            if isinstance(self.perpendicular_bar_func, str):
                val = pd.Series(bar_length).agg(self.perpendicular_bar_func)
            else:
                values = self.df_values.iloc[i]
                ranks = self.df_ranks.iloc[i]
                val = self.perpendicular_bar_func(values, ranks)
            if self.orientation == 'h':
                ax.axvline(val, lw=8, color='.5', zorder=0.5, alpha=0.5)
            else:
                ax.axhline(val, lw=8, color='.5', zorder=0.5, alpha=0.5)

        # Tight layout
        fig.tight_layout(pad=1.5)

        # Render to PNG bytes
        buf = BytesIO()
        fig.savefig(buf, format='png', dpi=self.dpi, facecolor=self.bg_color,
                    bbox_inches='tight', pad_inches=0.3)
        plt.close(fig)
        buf.seek(0)
        return buf.read()

    def _build_ffmpeg_command(self):
        """Build the ffmpeg command for piping frames."""
        if not shutil.which('ffmpeg'):
            raise RuntimeError(
                "ffmpeg not found. Install it: https://ffmpeg.org/download.html"
            )

        preset = self.preset_config

        cmd = [
            'ffmpeg',
            '-y',  # Overwrite output
            '-f', 'image2pipe',
            '-vcodec', 'png',
            '-r', str(self.fps),
            '-i', '-',  # Read from stdin
        ]

        if self.custom_ffmpeg_args:
            cmd.extend(self.custom_ffmpeg_args)
        elif preset['extension'] == '.gif':
            # Two-pass GIF with optimized palette
            # For GIF we need a different approach - use a temp palette
            cmd.extend([
                '-vf', f'fps={self.fps},scale={self.width}:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=256:stats_mode=diff[p];[s1][p]paletteuse=dither=floyd_steinberg',
            ])
        else:
            cmd.extend(preset['codec_args'])

        cmd.append(self.filename)
        return cmd

    def render(self):
        """Render the full animation to file."""
        self._setup_style()

        # Generate frame indices with pauses
        interval = self.period_length / self.steps_per_period
        pause_frames = int(self.end_period_pause // interval) if self.end_period_pause else 0

        frame_indices = []
        n_total = len(self.df_values)
        for i in range(n_total):
            frame_indices.append(i)
            if pause_frames and i % self.steps_per_period == 0 and i != 0 and i != n_total - 1:
                frame_indices.extend([i] * pause_frames)

        total_frames = len(frame_indices)
        cmd = self._build_ffmpeg_command()

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        try:
            for frame_num, i in enumerate(frame_indices):
                png_data = self._render_frame(i)
                proc.stdin.write(png_data)

                # Progress reporting
                if frame_num % 30 == 0 or frame_num == total_frames - 1:
                    pct = (frame_num + 1) / total_frames * 100
                    print(f'\rRendering: {pct:5.1f}% ({frame_num + 1}/{total_frames} frames)', end='', flush=True)

            proc.stdin.close()
            stdout, stderr = proc.communicate()

            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg failed:\n{stderr.decode()}")

            print(f'\nDone! Saved to {self.filename}')
            print(f'  Resolution: {self.width}x{self.height} @ {self.fps}fps')
            print(f'  Frames: {total_frames}')
            print(f'  Easing: {self.easing}')

        except BrokenPipeError:
            proc.kill()
            _, stderr = proc.communicate()
            raise RuntimeError(f"ffmpeg pipe broke:\n{stderr.decode()}")


def bar_chart_race_studio(df, filename, orientation='h', sort='desc', n_bars=None,
                          fixed_order=False, fixed_max=False, steps_per_period=30,
                          period_length=500, end_period_pause=0,
                          interpolate_period=False, period_label=True,
                          period_template=None, period_summary_func=None,
                          perpendicular_bar_func=None, colors=None, title=None,
                          bar_size=0.85, bar_textposition='outside',
                          bar_texttemplate='{x:,.0f}', bar_label_font=None,
                          tick_label_font=None, tick_template='{x:,.0f}',
                          shared_fontdict=None, scale='linear',
                          bar_kwargs=None, filter_column_colors=False,
                          preset='web', easing='ease_in_out_cubic',
                          bg_color='#ffffff', bar_edge_color='#ffffff',
                          bar_edge_width=1.5, bar_alpha=0.92,
                          grid_color='#e8e8e8', grid_alpha=0.6,
                          font_family=None, title_size=28,
                          period_label_size=48, bar_label_size=14,
                          tick_label_size=13, custom_ffmpeg_args=None,
                          dpi_override=None, fps_override=None,
                          width_override=None, height_override=None):
    '''
    Create a studio-quality animated bar chart race video.

    This renderer bypasses matplotlib's animation system entirely, instead
    rendering individual high-DPI frames and piping them directly to ffmpeg
    with professional encoding presets. Combined with easing functions for
    smooth motion, this produces broadcast/cinema quality output.

    Parameters
    ----------
    df : pandas DataFrame
        Wide-format DataFrame. Each row = time period, each column = category.

    filename : str
        Output file path. Extension should match preset (.mp4, .mov, .gif).

    orientation, sort, n_bars, fixed_order, fixed_max, steps_per_period,
    period_length, end_period_pause, interpolate_period, period_label,
    period_template, period_summary_func, perpendicular_bar_func, colors,
    title, bar_size, bar_textposition, bar_texttemplate, bar_label_font,
    tick_label_font, tick_template, shared_fontdict, scale, bar_kwargs,
    filter_column_colors
        Same as `bar_chart_race()`. See its docstring for details.

    preset : str, default 'web'
        Encoding preset. Options:
        - 'web': 1080p H.264, great quality, small files (default)
        - 'broadcast': 1080p ProRes 422 HQ, for editing in Premiere/DaVinci
        - '4k': 3840x2160 H.265, maximum visual quality
        - 'social': 1080x1080 square, optimized for Instagram/TikTok
        - 'gif_hd': 720p animated GIF with optimized palette

    easing : str or callable, default 'ease_in_out_cubic'
        Easing function for smooth bar transitions. Options:
        'linear', 'ease_in_quad', 'ease_out_quad', 'ease_in_out_quad',
        'ease_in_cubic', 'ease_out_cubic', 'ease_in_out_cubic',
        'ease_in_out_quart', 'ease_in_out_sine', 'ease_out_expo',
        'ease_out_back'
        Or pass any callable that maps [0,1] -> [0,1].

    bg_color : str, default '#ffffff'
        Background color.

    bar_edge_color : str, default '#ffffff'
        Bar edge/border color.

    bar_edge_width : float, default 1.5
        Bar edge width in points.

    bar_alpha : float, default 0.92
        Bar opacity.

    grid_color : str, default '#e8e8e8'
        Grid line color.

    grid_alpha : float, default 0.6
        Grid line opacity.

    font_family : str, default None
        Font family (e.g., 'Helvetica Neue', 'Inter', 'Roboto').

    title_size : int, default 28
        Title font size at 1080p (auto-scaled for other resolutions).

    period_label_size : int, default 48
        Period label size at 1080p.

    bar_label_size : int, default 14
        Bar value label size at 1080p.

    tick_label_size : int, default 13
        Tick label size at 1080p.

    custom_ffmpeg_args : list, default None
        Override preset codec args with custom ffmpeg arguments.

    dpi_override : int, default None
        Override calculated DPI.

    fps_override : int, default None
        Override preset FPS.

    width_override : int, default None
        Override preset width.

    height_override : int, default None
        Override preset height.

    Returns
    -------
    None. Video is saved to `filename`.

    Examples
    --------
    import bar_chart_race as bcr
    df = bcr.load_dataset('covid19')

    # Quick web-quality video
    bcr.bar_chart_race_studio(df, 'covid.mp4', n_bars=10,
                               title='COVID-19 Deaths by Country')

    # Broadcast quality for editing
    bcr.bar_chart_race_studio(df, 'covid.mov', n_bars=10,
                               preset='broadcast',
                               easing='ease_in_out_quart',
                               font_family='Helvetica Neue')

    # 4K with custom easing
    bcr.bar_chart_race_studio(df, 'covid_4k.mp4', n_bars=15,
                               preset='4k',
                               easing='ease_out_expo',
                               period_template='%B %d, %Y')
    '''
    renderer = _StudioBarChartRace(
        df, filename, orientation, sort, n_bars, fixed_order, fixed_max,
        steps_per_period, period_length, end_period_pause, interpolate_period,
        period_label, period_template, period_summary_func,
        perpendicular_bar_func, colors, title, bar_size, bar_textposition,
        bar_texttemplate, bar_label_font, tick_label_font, tick_template,
        shared_fontdict, scale, bar_kwargs, filter_column_colors,
        preset, easing, bg_color, bar_edge_color, bar_edge_width, bar_alpha,
        grid_color, grid_alpha, font_family, title_size, period_label_size,
        bar_label_size, tick_label_size, custom_ffmpeg_args, dpi_override,
        fps_override, width_override, height_override,
    )
    renderer.render()
