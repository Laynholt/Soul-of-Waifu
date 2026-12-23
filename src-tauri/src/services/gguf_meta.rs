use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_KV_COUNT: u64 = 4096;
const MAX_KEY_BYTES: u64 = 512;
const MAX_STRING_BYTES: u64 = 256 * 1024;
const MAX_HEADER_BYTES: u64 = 2 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GgufMetaInfo {
    pub architecture: String,
    pub block_count: Option<u32>,
    pub context_length: Option<u32>,
    pub head_count_kv: Option<u32>,
    pub embedding_length: Option<u32>,
    pub expert_count: Option<u32>,
    pub file_type: Option<u32>,
}

struct BoundedReader<'a, R: Read + Seek> {
    inner: &'a mut R,
    remaining: u64,
}

impl<'a, R: Read + Seek> BoundedReader<'a, R> {
    fn new(inner: &'a mut R, budget: u64) -> Self {
        Self {
            inner,
            remaining: budget,
        }
    }

    fn consume(&mut self, n: u64) -> Option<()> {
        self.remaining = self.remaining.checked_sub(n)?;
        Some(())
    }

    fn read_bytes(&mut self, buf: &mut [u8]) -> Option<()> {
        self.consume(buf.len() as u64)?;
        self.inner.read_exact(buf).ok()
    }

    fn skip_bytes(&mut self, n: u64) -> Option<()> {
        self.consume(n)?;
        let offset = i64::try_from(n).ok()?;
        self.inner.seek(SeekFrom::Current(offset)).ok()?;
        Some(())
    }

    fn read_u32(&mut self) -> Option<u32> {
        let mut b = [0u8; 4];
        self.read_bytes(&mut b)?;
        Some(u32::from_le_bytes(b))
    }

    fn read_i32(&mut self) -> Option<i32> {
        let mut b = [0u8; 4];
        self.read_bytes(&mut b)?;
        Some(i32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Option<u64> {
        let mut b = [0u8; 8];
        self.read_bytes(&mut b)?;
        Some(u64::from_le_bytes(b))
    }

    fn read_i64(&mut self) -> Option<i64> {
        let mut b = [0u8; 8];
        self.read_bytes(&mut b)?;
        Some(i64::from_le_bytes(b))
    }

    fn read_string(&mut self, max_len: u64) -> Option<String> {
        let len = self.read_u64()?;
        if len > max_len || len > self.remaining {
            return None;
        }
        let len_usize = usize::try_from(len).ok()?;
        let mut buf = vec![0u8; len_usize];
        self.read_bytes(&mut buf)?;
        Some(String::from_utf8_lossy(&buf).into_owned())
    }

    fn skip_string(&mut self) -> Option<()> {
        let len = self.read_u64()?;
        if len > MAX_STRING_BYTES {
            return None;
        }
        self.skip_bytes(len)
    }

    fn scalar_size(vtype: u32) -> Option<u64> {
        match vtype {
            0 | 1 | 7 => Some(1),  // UINT8, INT8, BOOL
            2 | 3 => Some(2),      // UINT16, INT16
            4 | 5 | 6 => Some(4),  // UINT32, INT32, FLOAT32
            10 | 11 | 12 => Some(8), // UINT64, INT64, FLOAT64
            _ => None,
        }
    }

    fn skip_value(&mut self, vtype: u32, depth: u8) -> Option<()> {
        if depth > 4 {
            return None;
        }
        if let Some(sz) = Self::scalar_size(vtype) {
            return self.skip_bytes(sz);
        }
        match vtype {
            8 => self.skip_string(),
            9 => {
                let elem_type = self.read_u32()?;
                let elem_count = self.read_u64()?;
                if let Some(sz) = Self::scalar_size(elem_type) {
                    let total = elem_count.checked_mul(sz)?;
                    if total > MAX_STRING_BYTES {
                        return None;
                    }
                    self.skip_bytes(total)
                } else {
                    if elem_count > MAX_KV_COUNT {
                        return None;
                    }
                    for _ in 0..elem_count {
                        self.skip_value(elem_type, depth + 1)?;
                    }
                    Some(())
                }
            }
            _ => None,
        }
    }

    fn read_uint_as_u32(&mut self, vtype: u32) -> Option<Option<u32>> {
        match vtype {
            4 => Some(Some(self.read_u32()?)),
            5 => {
                let v = self.read_i32()?;
                Some(u32::try_from(v).ok())
            }
            10 => {
                let v = self.read_u64()?;
                Some(u32::try_from(v).ok())
            }
            11 => {
                let v = self.read_i64()?;
                Some(u32::try_from(v).ok())
            }
            _ => {
                self.skip_value(vtype, 0)?;
                Some(None)
            }
        }
    }
}

fn is_tracked_numeric_key(key: &str) -> bool {
    key == "general.file_type"
        || key.ends_with(".block_count")
        || key.ends_with(".context_length")
        || key.ends_with(".attention.head_count_kv")
        || key.ends_with(".embedding_length")
        || key.ends_with(".expert_count")
}

pub fn read_gguf_meta_from_reader<R: Read + Seek>(reader: &mut R) -> Option<GgufMetaInfo> {
    let mut r = BoundedReader::new(reader, MAX_HEADER_BYTES);
    let mut magic = [0u8; 4];
    r.read_bytes(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return None;
    }
    let version = r.read_u32()?;
    if !(2..=3).contains(&version) {
        return None;
    }
    let _tensor_count = r.read_u64()?;
    let kv_count = r.read_u64()?;
    if kv_count > MAX_KV_COUNT {
        return None;
    }

    let mut architecture: Option<String> = None;
    let mut numbers: HashMap<String, u32> = HashMap::new();

    for _ in 0..kv_count {
        let Some(key) = r.read_string(MAX_KEY_BYTES) else {
            break;
        };
        let Some(vtype) = r.read_u32() else {
            break;
        };

        if key == "general.architecture" && vtype == 8 {
            match r.read_string(MAX_KEY_BYTES) {
                Some(arch) if !arch.trim().is_empty() => architecture = Some(arch),
                _ => return None,
            }
        } else if is_tracked_numeric_key(&key) {
            match r.read_uint_as_u32(vtype) {
                Some(Some(v)) => {
                    numbers.insert(key, v);
                }
                Some(None) => {}
                None => break,
            }
        } else if r.skip_value(vtype, 0).is_none() {
            // Stop cleanly once large tokenizer arrays or header budget limits are hit.
            break;
        }
    }

    let arch = architecture?;
    Some(GgufMetaInfo {
        block_count: numbers.get(&format!("{}.block_count", arch)).copied(),
        context_length: numbers.get(&format!("{}.context_length", arch)).copied(),
        head_count_kv: numbers.get(&format!("{}.attention.head_count_kv", arch)).copied(),
        embedding_length: numbers.get(&format!("{}.embedding_length", arch)).copied(),
        expert_count: numbers.get(&format!("{}.expert_count", arch)).copied(),
        file_type: numbers.get("general.file_type").copied(),
        architecture: arch,
    })
}

pub fn read_gguf_meta(path: &Path) -> Option<GgufMetaInfo> {
    let file = File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    read_gguf_meta_from_reader(&mut reader)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
        push_gguf_str(buf, key);
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        push_gguf_str(buf, val);
    }

    fn push_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
        push_gguf_str(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        buf.extend_from_slice(&val.to_le_bytes());
    }

    #[test]
    fn test_valid_gguf_v3_extracts_arch_layers_ctx_and_moe() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&7u64.to_le_bytes()); // kv_count

        push_kv_str(&mut buf, "general.architecture", "qwen3moe");
        push_kv_u32(&mut buf, "general.file_type", 15);
        push_kv_u32(&mut buf, "qwen3moe.block_count", 48);
        push_kv_u32(&mut buf, "qwen3moe.context_length", 40960);
        push_kv_u32(&mut buf, "qwen3moe.attention.head_count_kv", 4);
        push_kv_u32(&mut buf, "qwen3moe.embedding_length", 2048);
        push_kv_u32(&mut buf, "qwen3moe.expert_count", 128);

        let mut cursor = Cursor::new(buf);
        let meta = read_gguf_meta_from_reader(&mut cursor).expect("valid GGUF v3 header should parse");
        assert_eq!(meta.architecture, "qwen3moe");
        assert_eq!(meta.block_count, Some(48));
        assert_eq!(meta.context_length, Some(40960));
        assert_eq!(meta.head_count_kv, Some(4));
        assert_eq!(meta.embedding_length, Some(2048));
        assert_eq!(meta.expert_count, Some(128));
        assert_eq!(meta.file_type, Some(15));
    }

    #[test]
    fn test_invalid_magic_returns_none() {
        let mut cursor = Cursor::new(b"NOT_A_GGUF_FILE_12345678".to_vec());
        assert_eq!(read_gguf_meta_from_reader(&mut cursor), None);
    }

    #[test]
    fn test_truncated_or_huge_string_len_never_panics() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        // Crafted huge key string length u64::MAX
        buf.extend_from_slice(&u64::MAX.to_le_bytes());

        let mut cursor = Cursor::new(buf);
        assert_eq!(read_gguf_meta_from_reader(&mut cursor), None);
    }
}
