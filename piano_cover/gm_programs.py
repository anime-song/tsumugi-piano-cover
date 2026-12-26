"""tsumugi の Render & Compare の楽器判定が書くトラック名 (GM の楽器名) を、tsumugi の楽器クラスに戻す表。

tsumugi は楽器の再判定を Render & Compare で行う (refine_with_render_compare) と、トラック名を楽器クラス名
("electric_guitar_clean") ではなく GM の楽器名 ("Electric Guitar (clean)") にする。カバーモデルは楽器クラス名で
学習しているので、読むときにクラスに戻す。表は tsumugi の instrument_agnostic_amt/taxonomy/instrument_merge.json
(GM の 128 音色がそれぞれ 1 つのクラスに属する) から作った。名前は tsumugi の get_gm_program_name と同じ。
"""

from __future__ import annotations

GM_NAME_TO_CLASS = {
    "Acoustic Grand Piano": "piano",  # 0
    "Bright Acoustic Piano": "piano",  # 1
    "Electric Grand Piano": "electric_piano",  # 2
    "Honky-tonk Piano": "piano",  # 3
    "Electric Piano 1": "electric_piano",  # 4
    "Electric Piano 2": "electric_piano",  # 5
    "Harpsichord": "plucked_keyboard",  # 6
    "Clavinet": "plucked_keyboard",  # 7
    "Celesta": "chromatic_percussion",  # 8
    "Glockenspiel": "chromatic_percussion",  # 9
    "Music Box": "chromatic_percussion",  # 10
    "Vibraphone": "chromatic_percussion",  # 11
    "Marimba": "chromatic_percussion",  # 12
    "Xylophone": "chromatic_percussion",  # 13
    "Tubular Bells": "chromatic_percussion",  # 14
    "Dulcimer": "chromatic_percussion",  # 15
    "Drawbar Organ": "organ",  # 16
    "Percussive Organ": "organ",  # 17
    "Rock Organ": "organ",  # 18
    "Church Organ": "organ",  # 19
    "Reed Organ": "organ",  # 20
    "Accordion": "accordion_family",  # 21
    "Harmonica": "harmonica",  # 22
    "Tango Accordion": "accordion_family",  # 23
    "Acoustic Guitar (nylon)": "acoustic_guitar",  # 24
    "Acoustic Guitar (steel)": "acoustic_guitar",  # 25
    "Electric Guitar (jazz)": "electric_guitar_clean",  # 26
    "Electric Guitar (clean)": "electric_guitar_clean",  # 27
    "Electric Guitar (muted)": "electric_guitar_muted",  # 28
    "Overdriven Guitar": "distorted_guitar",  # 29
    "Distortion Guitar": "distorted_guitar",  # 30
    "Guitar Harmonics": "guitar_harmonics",  # 31
    "Acoustic Bass": "acoustic_bass",  # 32
    "Electric Bass (finger)": "electric_bass",  # 33
    "Electric Bass (pick)": "electric_bass",  # 34
    "Fretless Bass": "electric_bass",  # 35
    "Slap Bass 1": "slap_bass",  # 36
    "Slap Bass 2": "slap_bass",  # 37
    "Synth Bass 1": "synth_bass",  # 38
    "Synth Bass 2": "synth_bass",  # 39
    "Violin": "strings",  # 40
    "Viola": "strings",  # 41
    "Cello": "strings",  # 42
    "Contrabass": "strings",  # 43
    "Tremolo Strings": "strings",  # 44
    "Pizzicato Strings": "pizzicato_strings",  # 45
    "Orchestral Harp": "orchestral_harp",  # 46
    "Timpani": "timpani",  # 47
    "String Ensemble 1": "strings",  # 48
    "String Ensemble 2": "strings",  # 49
    "Synth Strings 1": "strings",  # 50
    "Synth Strings 2": "strings",  # 51
    "Choir Aahs": "choir",  # 52
    "Voice Oohs": "choir",  # 53
    "Synth Choir": "choir",  # 54
    "Orchestra Hit": "orchestra_hit",  # 55
    "Trumpet": "brass",  # 56
    "Trombone": "brass",  # 57
    "Tuba": "brass",  # 58
    "Muted Trumpet": "brass",  # 59
    "French Horn": "brass",  # 60
    "Brass Section": "brass",  # 61
    "Synth Brass 1": "brass",  # 62
    "Synth Brass 2": "brass",  # 63
    "Soprano Sax": "sax",  # 64
    "Alto Sax": "sax",  # 65
    "Tenor Sax": "sax",  # 66
    "Baritone Sax": "sax",  # 67
    "Oboe": "orchestral_woodwind",  # 68
    "English Horn": "orchestral_woodwind",  # 69
    "Bassoon": "orchestral_woodwind",  # 70
    "Clarinet": "orchestral_woodwind",  # 71
    "Piccolo": "flute_pipe",  # 72
    "Flute": "flute_pipe",  # 73
    "Recorder": "flute_pipe",  # 74
    "Pan Flute": "flute_pipe",  # 75
    "Blown bottle": "flute_pipe",  # 76
    "Shakuhachi": "flute_pipe",  # 77
    "Whistle": "flute_pipe",  # 78
    "Ocarina": "flute_pipe",  # 79
    "Lead 1 (square)": "synth_lead",  # 80
    "Lead 2 (sawtooth)": "synth_lead",  # 81
    "Lead 3 (calliope)": "synth_lead",  # 82
    "Lead 4 chiff": "synth_lead",  # 83
    "Lead 5 (charang)": "synth_lead",  # 84
    "Lead 6 (voice)": "synth_lead",  # 85
    "Lead 7 (fifths)": "synth_lead",  # 86
    "Lead 8 (bass + lead)": "synth_lead",  # 87
    "Pad 1 (new age)": "synth_pad",  # 88
    "Pad 2 (warm)": "synth_pad",  # 89
    "Pad 3 (polysynth)": "synth_pad",  # 90
    "Pad 4 (choir)": "synth_pad",  # 91
    "Pad 5 (bowed)": "synth_pad",  # 92
    "Pad 6 (metallic)": "synth_pad",  # 93
    "Pad 7 (halo)": "synth_pad",  # 94
    "Pad 8 (sweep)": "synth_pad",  # 95
    "FX 1 (rain)": "synth_fx",  # 96
    "FX 2 (soundtrack)": "synth_fx",  # 97
    "FX 3 (crystal)": "synth_fx",  # 98
    "FX 4 (atmosphere)": "synth_fx",  # 99
    "FX 5 (brightness)": "synth_fx",  # 100
    "FX 6 (goblins)": "synth_fx",  # 101
    "FX 7 (echoes)": "synth_fx",  # 102
    "FX 8 (sci-fi)": "synth_fx",  # 103
    "Sitar": "ethnic",  # 104
    "Banjo": "ethnic",  # 105
    "Shamisen": "ethnic",  # 106
    "Koto": "ethnic",  # 107
    "Kalimba": "ethnic",  # 108
    "Bagpipe": "ethnic",  # 109
    "Fiddle": "ethnic",  # 110
    "Shanai": "ethnic",  # 111
    "Tinkle Bell": "percussive_fx",  # 112
    "Agogo": "percussive_fx",  # 113
    "Steel Drums": "percussive_fx",  # 114
    "Woodblock": "percussive_fx",  # 115
    "Taiko Drum": "percussive_fx",  # 116
    "Melodic Tom": "percussive_fx",  # 117
    "Synth Drum": "percussive_fx",  # 118
    "Reverse Cymbal": "percussive_fx",  # 119
    "Guitar Fret Noise": "sound_fx",  # 120
    "Breath Noise": "sound_fx",  # 121
    "Seashore": "sound_fx",  # 122
    "Bird Tweet": "sound_fx",  # 123
    "Telephone Ring": "sound_fx",  # 124
    "Helicopter": "sound_fx",  # 125
    "Applause": "sound_fx",  # 126
    "Gunshot": "sound_fx",  # 127
}
