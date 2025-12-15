from csdr.chain.demodulator import BaseDemodulatorChain, FixedIfSampleRateChain, FixedAudioRateChain, HdAudio, \
    MetaProvider, AudioServiceSelector, DialFrequencyReceiver
from csdr.module import PickleModule
from csdreti.modules import EtiDecoder
from csdr.module.toolbox import DablinModule
from pycsdr.modules import Downmix, Buffer, Shift, Writer
from pycsdr.types import Format
from typing import Optional
from random import random
from scipy.signal import resample_poly
import struct
from math import gcd

import logging

logger = logging.getLogger(__name__)


class DynamicAudioResampler(PickleModule):
    def __init__(self, target_rate: int = 48000):
        self.target_rate = target_rate
        self.input_rate = None
        self.up = None
        self.down = None
        self.first_chunk = True
        super().__init__()
    
    def process(self, data):
        if data is None or len(data) == 0:
            return data
        
        # Parse WAV header on first chunk
        if self.first_chunk:
            data = self._extract_rate_from_wav_header(data)
            self.first_chunk = False
        
        # If rate matches target, pass through
        if self.input_rate == self.target_rate:
            return data
        
        # Resample
        resampled = resample_poly(data, self.up, self.down)
        return resampled.astype(data.dtype)
    
    def _extract_rate_from_wav_header(self, data):
        """Parse WAV RIFF header to extract sample rate."""
        try:
            # Convert to bytes if needed
            if isinstance(data, memoryview):
                data = bytes(data)
            
            # Check for RIFF header
            if data[:4] != b'RIFF':
                logger.warning("Data doesn't start with RIFF header")
                return data
            
            # Find 'fmt ' chunk (typically at offset 12)
            fmt_pos = data.find(b'fmt ')
            if fmt_pos == -1:
                logger.warning("No fmt chunk found in WAV header")
                return data
            
            # Sample rate is at offset +8 from 'fmt ' (32-bit little endian)
            rate_offset = fmt_pos + 8
            if len(data) < rate_offset + 4:
                logger.warning("Incomplete WAV header")
                return data
            
            self.input_rate = struct.unpack('<I', data[rate_offset:rate_offset+4])[0]
            g = gcd(self.input_rate, self.target_rate)
            self.up = self.target_rate // g
            self.down = self.input_rate // g
            logger.info(f"WAV detected: {self.input_rate} Hz → {self.target_rate} Hz")
            
            # Find 'data' chunk and return only audio data (strip header)
            data_pos = data.find(b'data')
            if data_pos != -1:
                audio_start = data_pos + 8  # Skip 'data' and size field
                return data[audio_start:]
            
            return data
        except Exception as e:
            logger.error(f"Error parsing WAV header: {e}")
            return data


class MetaProcessor(PickleModule):
    def __init__(self, shifter: Shift):
        self.shifter = shifter
        self.shift = 0.0
        self.coarse_increment = -32 / 2048000
        self.fine_increment = - (1/3) / 2048000
        # carrier spacing is 1kHz, don't drift further than that.
        self.max_shift = 1000 / 2048000
        super().__init__()

    def process(self, data):
        result = {}
        for key, value in data.items():
            if key == "coarse_frequency_shift":
                if value > 0:
                    self._nudgeShift(random() * self.coarse_increment)
                else:
                    self._nudgeShift(random() * -self.coarse_increment)
            elif key == "fine_frequency_shift":
                if abs(value) > 10:
                    self._nudgeShift(self.fine_increment * value)
            else:
                # pass through everything else
                result[key] = value
        # don't send out data if there was nothing interesting for the client
        if not result:
            return
        result["mode"] = "DAB"
        return result

    def _nudgeShift(self, amount):
        self.shift += amount
        if self.shift > self.max_shift:
            self.shift = self.max_shift
        elif self.shift < -self.max_shift:
            self.shift = -self.max_shift
        logger.debug("new shift: %f", self.shift)
        self.shifter.setRate(self.shift)

    def resetShift(self):
        logger.debug("resetting shift")
        self.shift = 0
        self.shifter.setRate(0)


class Dablin(BaseDemodulatorChain, FixedIfSampleRateChain, FixedAudioRateChain, HdAudio, MetaProvider, AudioServiceSelector, DialFrequencyReceiver):
    def __init__(self, outputRate: int = 48000):
        self.outputRate = outputRate
        shift = Shift(0)
        self.decoder = EtiDecoder()

        metaBuffer = Buffer(Format.CHAR)
        self.decoder.setMetaWriter(metaBuffer)
        self.processor = MetaProcessor(shift)
        self.processor.setReader(metaBuffer.getReader())
        # use a dummy to start with. it won't run without.
        # will be replaced by setMetaWriter().
        self.processor.setWriter(Buffer(Format.CHAR))

        self.dablin = DablinModule()
        self.resampler = DynamicAudioResampler(target_rate=self.outputRate)

        workers = [
            shift,
            self.decoder,
            self.dablin,
            self.resampler,
            Downmix(Format.FLOAT),
        ]
        super().__init__(workers)

    def _connect(self, w1, w2, buffer: Optional[Buffer] = None) -> None:
        if isinstance(w2, EtiDecoder):
            # eti decoder needs big chunks of data
            buffer = Buffer(w1.getOutputFormat(), size=2097152)
        super()._connect(w1, w2, buffer)

    def getFixedIfSampleRate(self) -> int:
        return 2048000

    def getFixedAudioRate(self) -> int:
        return self.outputRate

    def stop(self):
        self.processor.stop()

    def setMetaWriter(self, writer: Writer) -> None:
        self.processor.setWriter(writer)

    def setAudioServiceId(self, serviceId: int) -> None:
        self.decoder.setServiceIdFilter([serviceId])
        self.dablin.setDabServiceId(serviceId)

    def setDialFrequency(self, frequency: int) -> None:
        self.processor.resetShift()
