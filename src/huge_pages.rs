//! Backing large tables with huge pages, so that reads scattered over them rarely miss the
//! TLB as well as the cache.

/// Linux's transparent huge page size on x86-64.
pub const HUGE_PAGE_BYTES: usize = 2 * 1024 * 1024;

/// Asks the kernel to back `bytes` from `start` with transparent huge pages. Only a hint:
/// where it is refused (no THP support, or `start` unaligned) the memory keeps normal pages.
/// Advise memory before writing it, so that its pages are faulted in huge.
#[cfg(target_os = "linux")]
pub fn advise_huge_pages<T>(start: *const T, bytes: usize) {
    // SAFETY: MADV_HUGEPAGE only changes how pages are backed, never their contents or
    // validity, and the kernel refuses a range that is not mapped.
    let _refused = unsafe { libc::madvise(start.cast_mut().cast(), bytes, libc::MADV_HUGEPAGE) };
}

#[cfg(not(target_os = "linux"))]
pub const fn advise_huge_pages<T>(_start: *const T, _bytes: usize) {}

/// `len` copies of `value`, on huge pages from the first huge-page boundary they span.
pub fn huge_page_vec<T: Copy>(len: usize, value: T) -> Vec<T> {
    let mut values: Vec<T> = Vec::with_capacity(len);
    let bytes = len * size_of::<T>();
    let start = values.as_ptr().cast::<u8>();
    let to_boundary = start.align_offset(HUGE_PAGE_BYTES);
    if let Some(aligned_bytes) = bytes.checked_sub(to_boundary) {
        advise_huge_pages(start.wrapping_add(to_boundary), aligned_bytes);
    }
    values.resize(len, value);
    values
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_vector_spanning_huge_pages_holds_every_value() {
        let len = 3 * HUGE_PAGE_BYTES / size_of::<i16>() + 1;

        let values = huge_page_vec(len, -7i16);

        assert_eq!(values.len(), len);
        assert!(values.iter().all(|&value| value == -7));
    }

    #[test]
    fn a_vector_smaller_than_a_huge_page_holds_every_value() {
        assert_eq!(huge_page_vec(3, 5i8), [5, 5, 5]);
    }

    #[test]
    fn a_vector_of_no_values_is_empty() {
        assert_eq!(huge_page_vec(0, 5i8), Vec::new());
    }
}
