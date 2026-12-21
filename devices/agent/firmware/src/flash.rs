//! Two independent sectors for a single turn. A missing, overlapping or
//! read-only partition must fail before the first write.

use acton_core::storage::{Bank, Flash};
use esp_bootloader_esp_idf::partitions::{
    DataPartitionSubType, Error, FlashRegion, FlashStorage, PARTITION_TABLE_MAX_LEN, PartitionType,
    read_partition_table,
};

const SECTOR: usize = 4096;
const BASE: u32 = 0x70000;
const END: u32 = BASE + 8192;

pub struct Banks<'a>(FlashRegion<'a, 'static>);

impl<'a> Banks<'a> {
    pub fn open(storage: &'a mut FlashStorage<'static>) -> Result<Self, Error> {
        let mut buf = [0; PARTITION_TABLE_MAX_LEN];
        let table = read_partition_table(storage, &mut buf)?;
        let mut entry = None;
        for part in table.iter() {
            let end = part
                .offset()
                .checked_add(part.len())
                .ok_or(Error::Invalid)?;
            if part.label_as_str() == "acton_turn" {
                if entry.is_some()
                    || part.partition_type() != PartitionType::Data(DataPartitionSubType::Undefined)
                    || part.offset() != BASE
                    || end != END
                    || part.flags() != 0
                {
                    return Err(Error::Invalid);
                }
                entry = Some(part);
            } else if part.offset() < END && end > BASE {
                return Err(Error::Invalid);
            }
        }
        let part = entry.ok_or(Error::Invalid)?;
        Ok(Self(part.as_flash_region(storage)?))
    }
}

fn address(bank: Bank, offset: usize, size: usize) -> Result<u32, Error> {
    if offset > SECTOR || size > SECTOR - offset {
        return Err(Error::OutOfBounds);
    }
    u32::try_from(bank.index() * SECTOR + offset).map_err(|_| Error::OutOfBounds)
}

impl Flash for Banks<'_> {
    type Error = Error;

    fn bank_size(&self) -> usize {
        SECTOR
    }

    fn read(&mut self, bank: Bank, offset: usize, out: &mut [u8]) -> Result<(), Error> {
        self.0.read(address(bank, offset, out.len())?, out)
    }

    fn program(&mut self, bank: Bank, offset: usize, data: &[u8]) -> Result<(), Error> {
        self.0.write(address(bank, offset, data.len())?, data)
    }

    fn erase(&mut self, bank: Bank) -> Result<(), Error> {
        let from = address(bank, 0, SECTOR)?;
        self.0.erase(from, address(bank, SECTOR, 0)?)
    }

    fn sync(&mut self) -> Result<(), Error> {
        // FlashRegion uses blocking ROM operations, with no buffered writes.
        Ok(())
    }
}
