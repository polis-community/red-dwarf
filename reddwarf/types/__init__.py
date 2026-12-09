from typing import TypeAlias

# Participant/statement ID as accepted by the pipeline. Polis uses ints, but
# other data sources may use strings.
Id: TypeAlias = int | str
