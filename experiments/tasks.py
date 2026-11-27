"""Published task definitions; no server paths or historical queue routing."""
from dataclasses import dataclass

JARVIS_SHA256 = '03e5af365067117d97c73b83fc74b86f79cdba4cc592b346f5aa2209a24c3925'
MP_SHA256 = '0f5deb0beebd22131b98ab2be551b12edfed9838841e627210f564c4e83f425f'
SPLIT_KEYS = ('id_train', 'id_val', 'id_test')


@dataclass(frozen=True)
class Task:
    dataset: str
    name: str
    target: str
    split_counts: tuple
    dataset_sha256: str
    units: str
    raw_count: int

    @property
    def slug(self):
        return self.dataset + '_' + self.name


TASKS = (
    Task('jarvis', 'formation_energy', 'formation_energy_peratom', (44578,5572,5572), JARVIS_SHA256, 'eV/atom', 55723),
    Task('jarvis', 'mbj_bandgap', 'mbj_bandgap', (14537,1817,1817), JARVIS_SHA256, 'eV', 55723),
    Task('jarvis', 'ehull', 'ehull', (44296,5537,5537), JARVIS_SHA256, 'eV', 55723),
    Task('jarvis', 'total_energy', 'optb88vdw_total_energy', (44578,5572,5572), JARVIS_SHA256, 'eV/atom', 55723),
    Task('mp', 'formation_energy', 'e_form', (60000,5000,4239), MP_SHA256, 'eV/atom', 69239),
    Task('mp', 'bandgap', 'gap pbe', (60000,5000,4239), MP_SHA256, 'eV', 69239),
    Task('mp', 'bulk_modulus', 'bulk_modulus_log10_gpa', (4664,393,393),
         'a988a6d225dea826926c862badca5b845d541ad01edf64e8503e1d59ae1fa3fe', 'log10(GPa)', 5450),
    Task('mp', 'shear_modulus', 'shear_modulus_log10_gpa', (4664,392,393),
         'f2128611ea1a989a971db8ee357d19519c4bcff6b3257f017b51b9208715e8aa', 'log10(GPa)', 5449),
)
TASK_BY_NAME = {task.slug: task for task in TASKS}
