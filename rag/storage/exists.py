class DocumentExists(ValueError):
    def __init__(self, name: str):
        super().__init__(f"{name} is already in the library. Replace it, or rename the file.")
