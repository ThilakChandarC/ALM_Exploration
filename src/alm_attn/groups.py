"""Where every dataset sits in the study table: columns = task type, rows = audio type.

    task types : transcription, mcq, captioning, classification, open_qa, instruction_following
    audio types: speech, music, sound, mixed (several kinds in one clip), spatial (left / right / centre questions),
                 multi-clip (2-3 clips in one prompt), various (MMAU-Pro open questions, content not labelled),
                 image (the FastV vision datasets)

                 transcription      mcq                                   captioning        classification
    speech       LibriSpeech-long,  RACE, YODAS2-MCQA, SLUE, MMAU Speech,  -                 VESUS, MMAU-MELD,
                 YODAS English      MMAU-VoxCeleb, MMAU-Pro Speech,                         VoxCeleb age / gender,
                                    MMAU-Pro Voice chat                                     HAD
    music        -                  MMAU Music, MMAU-Pro Music             -                 GTZAN
    sound        -                  MMAU Sound, MMAU-Pro Sound             AudioCaps, Clotho TAU, DESED
    mixed        -                  MMAU-Pro Mixed                         -                 -
    spatial      -                  MMAU-Pro Spatial                       -                 -
    multi-clip   -                  MMAU-Pro Multi                         -                 -

    open_qa: MMAU-Pro Open (various)        instruction_following: MMAU-Pro IF (speech, music, sound)

Results are written to ``<out_dir>/<task type>/<audio type>/<dataset>/`` and compared per task type, per audio type
and per cell of this table.
"""

TASK_TYPES = ("transcription", "mcq", "captioning", "classification", "open_qa", "instruction_following")
AUDIO_TYPES = ("speech", "music", "sound", "mixed", "spatial", "multi-clip", "various", "image")

GROUPS = {  # dataset -> (task type, audio type)
    # speech
    "librispeech": ("transcription", "speech"),
    "yodas_en": ("transcription", "speech"),
    "race": ("mcq", "speech"),
    "yodas_mcq": ("mcq", "speech"),
    "slue": ("mcq", "speech"),
    "mmau_speech": ("mcq", "speech"),
    "mmau_voxceleb": ("mcq", "speech"),
    "mmau_pro_speech": ("mcq", "speech"),
    "mmau_pro_voice_chat": ("mcq", "speech"),  # the question itself is spoken in the audio
    "vesus": ("classification", "speech"),
    "mmau_meld": ("classification", "speech"),
    "vox_gender": ("classification", "speech"),
    "vox_age": ("classification", "speech"),
    "had": ("classification", "speech"),  # real vs partly synthesized speech
    "mmau_pro_if_speech": ("instruction_following", "speech"),
    # music
    "mmau_music": ("mcq", "music"),
    "mmau_pro_music": ("mcq", "music"),
    "gtzan": ("classification", "music"),
    "mmau_pro_if_music": ("instruction_following", "music"),
    # sound
    "mmau_sound": ("mcq", "sound"),
    "mmau_pro_sound": ("mcq", "sound"),
    "audiocaps": ("captioning", "sound"),
    "clotho": ("captioning", "sound"),
    "tau": ("classification", "sound"),
    "desed": ("classification", "sound"),
    "mmau_pro_if_sound": ("instruction_following", "sound"),
    # other MMAU-Pro parts
    "mmau_pro_mixed": ("mcq", "mixed"),
    "mmau_pro_spatial": ("mcq", "spatial"),
    "mmau_pro_multi": ("mcq", "multi-clip"),
    "mmau_pro_open": ("open_qa", "various"),
    # vision datasets of FastV
    "flickr30k": ("captioning", "image"),
    "aokvqa": ("mcq", "image"),
    "mmmu": ("mcq", "image"),
    "pcabench": ("mcq", "image"),
}


def group_of(task):
    return GROUPS[task]
