from . import *
from .mne_processing import MNEProcessing

class DataManager:
    @staticmethod
    def load_raw(filepath):
        raw = mne.io.read_raw_edf(filepath, preload=True, encoding="latin1", infer_types=True)
        raw.pick(['T7', 'T8'])
        raw.set_channel_types({'T7': 'eeg', 'T8': 'eeg'})
        raw.set_montage(mne.channels.make_standard_montage('standard_1005'))
        # print(raw.info)
        return raw

    # Markers file loading
    @staticmethod
    def load_markers(filepath):
        markers = pandas.read_csv(filepath, header=0).to_dict(orient='records')
        return markers

    @staticmethod
    def split_record(raw, markers):
        infos = []
        segments = []

        for idx, marker in enumerate(markers):
            # Get marker info
            marker_type = marker.get('type', '')
            marker_value = marker.get('marker_value', '')
            marker_id = marker.get('marker_id', '')

            if (idx == 0 or idx == 1) and "Baseline" in marker_type:
                baseline_start_offset = cst.BASELINE_START_OFFSET
                baseline_end_offset = cst.BASELINE_END_OFFSET
            else:
                baseline_start_offset = baseline_end_offset = 0

            tmin = float(marker['latency']) + baseline_start_offset
            duration = float(marker['duration']) - (baseline_start_offset + baseline_end_offset)
            start_timestamp = float(marker['timestamp']) + baseline_start_offset
            tmax = tmin + duration

            # Ensure times are within recording bounds
            tmin_crop = max(0, tmin)
            tmax_crop = min(raw.times[-1], tmax)

            if tmin >= tmax:
                print(f"Skipping marker {marker_type}: invalid time range")
                continue

            # Crop the raw data for this segment and remove DC offset
            raw_seg = raw.copy().crop(tmin=tmin_crop, tmax=tmax_crop)
            raw_seg = MNEProcessing.remove_dc(raw_seg)
            raw_seg.info['description'] = marker_type

            infos.append({
                'label': marker_type,
                'value': marker_value,
                'marker_id': marker_id,
                'tmin': tmin,
                'tmax': tmax,
                'tmin_crop': tmin_crop,
                'tmax_crop': tmax_crop,
                'start_timestamp': start_timestamp,
                'duration': duration
            })

            segments.append(raw_seg)

            print(
                f"Extracted segment '{marker_type}' (value={marker_value}): {tmin:.2f}s - {tmax:.2f}s ({tmax - tmin:.2f}s duration)")

        return infos, segments