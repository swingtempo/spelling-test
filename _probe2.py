import ctypes
import struct

import espeakng_loader

espeakng_loader.make_library_available()
lib = espeakng_loader.load_library()
lib.espeak_ng_InitializePath.argtypes = [ctypes.c_char_p]
lib.espeak_ng_InitializePath(espeakng_loader.get_data_path().encode())
lib.espeak_ng_Initialize.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
lib.espeak_ng_Initialize(None)
lib.espeak_ng_InitializeOutput.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
lib.espeak_ng_InitializeOutput(0x1, 2000, None)

_PHO = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_int)
_SAMP = ctypes.CFUNCTYPE(None, ctypes.c_int16)

class Hooks(ctypes.Structure):
    _fields_ = [
        ("outputPhoSymbol", _PHO),
        ("outputSilence", _SAMP),
        ("outputVoiced", _SAMP),
        ("outputUnvoiced", _SAMP),
    ]

lib.espeak_ng_SetVoiceByName.argtypes = [ctypes.c_char_p]
lib.espeak_ng_SetVoiceByName(b"en-us")
lib.espeak_ng_SetParameter.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
lib.espeak_ng_SetParameter(1, 150, 0)
lib.espeak_ng_SetParameter(2, 50, 0)

import sys

def synth(name, text):
    samples = []

    def _samp(v):
        samples.append(int(v))

    refs = [_PHO(lambda *_a: None)] + [_SAMP(_samp) for _ in range(3)]
    h = Hooks(*refs)
    lib.espeak_ng_SetOutputHooks.argtypes = [ctypes.POINTER(Hooks)]
    lib.espeak_ng_SetOutputHooks(ctypes.byref(h))
    lib.espeak_ng_Synthesize.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint, ctypes.c_int,
        ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint), ctypes.c_void_p]
    uid = ctypes.c_uint(0)
    ret = lib.espeak_ng_Synthesize(text.encode(), len(text.encode()), 0, 0, 0, 0, ctypes.byref(uid), None)
    rate = lib.espeak_ng_GetSampleRate()
    dur = len(samples) / rate
    non = sum(1 for s in samples if abs(s) > 30)
    print(f"{name:28s} ret={ret:#010x} {len(samples):7d} samples  {dur:5.2f}s  non-silent {non}")
    open(f"probe_{name}.wav", "wb").write(
        b"RIFF" + struct.pack("<I", 36 + 2 * len(samples)) + b"WAVEfmt " +
        struct.pack("<IHIIHH", 16, 1, 1, rate, rate * 2, 2) + b"data" +
        struct.pack("<I", 2 * len(samples)) + b"".join(struct.pack("<h", s) for s in samples))

# A: the word, plain (baseline)
synth("a_plain", "vigilant")
# B: SSML override, stress mark kept
synth("b_ssml_stress", '<speak><phoneme alphabet="ipa" ph="ˈvi dʒ ə l ə n t">vigilant</phoneme></speak>')
# C: SSML override, stress stripped
synth("c_ssml_nostress", '<speak><phoneme alphabet="ipa" ph="vi dʒ ə l ə n t">vigilant</phoneme></speak>')
# D: current raw /.../ phoneme input (the "reading each character" one)
synth("d_raw_phoneme", "/vi dʒ ə l ə n t/")
# E: brackish via SSML (word with a j in the CSV)
synth("e_brackish", '<speak><phoneme alphabet="ipa" ph="bræ kɪʃ">brackish</phoneme></speak>')
