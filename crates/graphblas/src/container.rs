//! Moving a matrix's content out to bytes and back: `GxB_Container`.
//!
//! [`Matrix::unload`] moves a matrix's arrays into a [`Container`] in O(1)
//! and leaves the matrix empty. The container describes them with a
//! [`Header`] and holds them as five [`Part`]s, each a dense array that
//! [`Container::take`] hands out as an [`Array`] of bytes. Going back,
//! [`Array::from_bytes`] and [`Container::put`] rebuild the parts,
//! [`Container::set_header`] the description, and [`Matrix::load`] moves
//! it all into a matrix.
//!
//! # Loading checks the whole matrix
//!
//! `GxB_load_Matrix_from_Container` makes only O(1) checks: array lengths,
//! and that the last offset equals the entry count (`GB_load_from_container.c`).
//! An index out of range or out of order passes them and corrupts memory
//! later, and the bytes may come from outside the process (a `RESTORE`
//! payload, a file). So [`Matrix::load`] also runs `GxB_Matrix_fprint` at
//! `GxB_SILENT`, the full O(entries) check GraphBLAS recommends for this,
//! and [`Matrix::load_unchecked`] skips it for content the caller made
//! itself.
//!
//! What the check covers: every index in range and, row by row, strictly
//! increasing; the offsets, the hyper list and the bitmap. A container
//! marked jumbled is checked, sorted, and checked again, because the
//! check of a jumbled matrix lets a repeated column through. The check
//! never reads values; the one type with invalid bit patterns, `bool`, is
//! checked by [`Array::from_bytes`] instead.
//!
//! **Decision pending:** whether the full check is worth its cost on every
//! load is to be reviewed.
//!
//! # What is not carried over
//!
//! Two values in a `GxB_Container` describe this process, not the matrix,
//! and the bytes never set them: the arena the container header lives in,
//! and each array's arena (part of its `handling` code), which decide how
//! GraphBLAS frees them. Arrays built here are always allocated and loaded
//! with GraphBLAS's default allocator.

use std::{
    ffi::{CStr, CString, c_char, c_int, c_void},
    marker::PhantomData,
    ptr::null_mut,
};

use crate::{
    GrbType, Matrix, Orientation, Result, Sparsity, WaitMode,
    error::{Error, check, expect_success},
    handle, init,
    sys::{self, GrB_Index, GrB_Info, GrB_Type, GrB_Vector, GxB_Container, GxB_Option_Field},
};

/// Which of a container's five arrays.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Part {
    /// `p`: where each stored row (or column) starts in `Indices`.
    Offsets,
    /// `h`: which rows (or columns) are stored, for a hypersparse matrix.
    HyperList,
    /// `b`: which positions hold an entry, for a bitmap matrix.
    Bitmap,
    /// `i`: the column (or row) of each entry.
    Indices,
    /// `x`: the values; one value for an iso matrix.
    Values,
}

impl Part {
    /// Every part, in the order the engine's file format writes them.
    pub const ALL: [Self; 5] = [
        Self::Values,
        Self::HyperList,
        Self::Offsets,
        Self::Indices,
        Self::Bitmap,
    ];
}

/// How a container's arrays describe the matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub nrows: GrB_Index,
    pub ncols: GrB_Index,
    /// Rows with at least one entry, or -1 when unknown.
    pub nrows_nonempty: i64,
    /// Columns with at least one entry, or -1 when unknown.
    pub ncols_nonempty: i64,
    pub nvals: GrB_Index,
    /// Never [`Sparsity::Auto`].
    pub format: Sparsity,
    pub orientation: Orientation,
    /// One value stands for every entry.
    pub iso: bool,
    /// Indices within a row (or column) may be out of order.
    pub jumbled: bool,
}

/// The content of a matrix, out of it: a `GxB_Container`.
///
/// Made by [`Matrix::unload`], or empty by [`Container::new`] to be filled
/// from bytes. Dropping it frees whatever it still holds.
pub struct Container {
    raw: GxB_Container,
}

// SAFETY: a container is not tied to the thread that made it, and nothing
// else holds its handle. Not `Sync`: `take` and `put` write it.
unsafe impl Send for Container {}

impl Drop for Container {
    fn drop(&mut self) {
        // SAFETY: a live container, freed once, with the arrays it holds.
        let info = unsafe { sys::GxB_Container_free(&raw mut self.raw) };
        debug_assert_eq!(info, GrB_Info::GrB_SUCCESS);
    }
}

impl Container {
    /// An empty container: no parts, and a header of a `0 x 0` matrix.
    ///
    /// # Errors
    ///
    /// Out of memory, not initialised.
    pub fn new() -> Result<Self> {
        init::ensure_initialized()?;
        let mut raw = null_mut();
        // SAFETY: a valid out-pointer.
        check(unsafe { sys::GxB_Container_new(&raw mut raw) })?;
        Ok(Self { raw })
    }

    /// The header, as GraphBLAS left it.
    ///
    /// # Panics
    ///
    /// When the container holds a format or orientation code this crate
    /// does not know, which GraphBLAS never writes.
    #[must_use]
    pub fn header(&self) -> Header {
        // SAFETY: a live container; the fields are plain data.
        let c = unsafe { &*self.raw };
        Header {
            nrows: c.nrows,
            ncols: c.ncols,
            nrows_nonempty: c.nrows_nonempty,
            ncols_nonempty: c.ncols_nonempty,
            nvals: c.nvals,
            format: Sparsity::from_status(c.format),
            orientation: orientation_from_container(c.orientation),
            iso: c.iso,
            jumbled: c.jumbled,
        }
    }

    /// Replace the header. The parts are not checked against it here;
    /// [`Matrix::load`] checks the result.
    ///
    /// # Errors
    ///
    /// [`InvalidValue`](crate::ErrorKind::InvalidValue) for
    /// [`Sparsity::Auto`], which is a control, not a format.
    pub fn set_header(
        &mut self,
        header: Header,
    ) -> Result<()> {
        if header.format == Sparsity::Auto {
            return Err(Error::from_info(
                GrB_Info::GrB_INVALID_VALUE,
                "a container's format is hypersparse, sparse, bitmap or full, not auto".to_owned(),
            ));
        }
        // SAFETY: a live container, written through `&mut self`.
        let c = unsafe { &mut *self.raw };
        c.nrows = header.nrows;
        c.ncols = header.ncols;
        c.nrows_nonempty = header.nrows_nonempty;
        c.ncols_nonempty = header.ncols_nonempty;
        c.nvals = header.nvals;
        c.format = header.format.raw();
        c.orientation = orientation_to_container(header.orientation);
        c.iso = header.iso;
        c.jumbled = header.jumbled;
        Ok(())
    }

    fn part(
        &self,
        part: Part,
    ) -> GrB_Vector {
        // SAFETY: a live container; reading a handle field.
        let c = unsafe { &*self.raw };
        match part {
            Part::Offsets => c.p,
            Part::HyperList => c.h,
            Part::Bitmap => c.b,
            Part::Indices => c.i,
            Part::Values => c.x,
        }
    }

    /// Move one part out, leaving that part empty.
    ///
    /// # Errors
    ///
    /// Out of memory.
    pub fn take(
        &mut self,
        part: Part,
    ) -> Result<Array> {
        let vector = self.part(part);
        let mut array = Array {
            data: null_mut(),
            element_type: null_mut(),
            len: 0,
            size: 0,
            handling: 0,
            _not_sync: PhantomData,
        };
        // SAFETY: a live vector of this container and valid out-pointers.
        // On success the array is the caller's, and `Array` gives it back
        // to GraphBLAS to free with the handling GraphBLAS reported.
        check(unsafe {
            sys::GxB_Vector_unload(
                vector,
                &raw mut array.data,
                &raw mut array.element_type,
                &raw mut array.len,
                &raw mut array.size,
                &raw mut array.handling,
                null_mut(),
            )
        })?;
        Ok(array)
    }

    /// Move an array in as one part, replacing what that part held.
    ///
    /// # Errors
    ///
    /// Out of memory. The array is freed whether or not this succeeds.
    pub fn put(
        &mut self,
        part: Part,
        mut array: Array,
    ) -> Result<()> {
        let vector = self.part(part);
        // SAFETY: a live vector and an array GraphBLAS can adopt with its
        // handling: one it unloaded itself, or one `from_bytes` allocated
        // with its default allocator. On success GraphBLAS nulls `data`
        // and owns the array; on failure `array` still owns it.
        check(unsafe {
            sys::GxB_Vector_load(
                vector,
                &raw mut array.data,
                array.element_type,
                array.len,
                array.size,
                array.handling,
                null_mut(),
            )
        })
    }
}

/// `GrB_ROWMAJOR` / `GrB_COLMAJOR`, as a container records orientation.
fn orientation_from_container(orientation: i32) -> Orientation {
    if orientation == sys::GrB_Orientation::GrB_COLMAJOR as i32 {
        Orientation::ByCol
    } else {
        assert_eq!(
            orientation,
            sys::GrB_Orientation::GrB_ROWMAJOR as i32,
            "GraphBLAS reported an unknown orientation"
        );
        Orientation::ByRow
    }
}

const fn orientation_to_container(orientation: Orientation) -> i32 {
    match orientation {
        Orientation::ByRow => sys::GrB_Orientation::GrB_ROWMAJOR as i32,
        Orientation::ByCol => sys::GrB_Orientation::GrB_COLMAJOR as i32,
    }
}

/// One part of a [`Container`]: a dense array of a built-in or
/// user-defined type, owned here and freed by GraphBLAS.
pub struct Array {
    data: *mut c_void,
    element_type: GrB_Type,
    /// Number of elements.
    len: u64,
    /// Bytes allocated, at least `len` elements' worth.
    size: u64,
    /// GraphBLAS's `handling` code: who frees `data`, and from which arena.
    handling: c_int,
    _not_sync: PhantomData<*mut c_void>,
}

// SAFETY: the array is plain memory that nothing else references.
unsafe impl Send for Array {}

impl Drop for Array {
    fn drop(&mut self) {
        if self.data.is_null() {
            return;
        }
        // Hand the array to a throwaway vector and free that: GraphBLAS
        // then frees it the way `handling` says, from the right arena.
        let mut vector = null_mut();
        // SAFETY: a valid out-pointer, then a live vector adopting an array
        // GraphBLAS made or `from_bytes` allocated for it.
        unsafe {
            let info = sys::GrB_Vector_new(&raw mut vector, self.element_type, 0);
            if info != GrB_Info::GrB_SUCCESS {
                // Out of memory: the array leaks rather than being freed
                // through the wrong allocator.
                return;
            }
            let info = sys::GxB_Vector_load(
                vector,
                &raw mut self.data,
                self.element_type,
                self.len,
                self.size,
                self.handling,
                null_mut(),
            );
            debug_assert_eq!(info, GrB_Info::GrB_SUCCESS);
            let info = sys::GrB_Vector_free(&raw mut vector);
            debug_assert_eq!(info, GrB_Info::GrB_SUCCESS);
        }
    }
}

/// `GxB_Type_size`.
fn type_size(element_type: GrB_Type) -> usize {
    let mut size = 0;
    // SAFETY: a live type and a valid out-pointer.
    let info = unsafe { sys::GxB_Type_size(&raw mut size, element_type) };
    expect_success(info, "GxB_Type_size");
    size
}

impl Array {
    /// Number of elements.
    #[must_use]
    pub const fn len(&self) -> u64 {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The element type's GraphBLAS name: `"GrB_UINT64"`, or the name a
    /// user-defined type was registered with.
    ///
    /// # Panics
    ///
    /// Never for a live type.
    #[must_use]
    pub fn element_type_name(&self) -> String {
        let mut name = [0 as c_char; sys::GxB_MAX_NAME_LEN as usize];
        // SAFETY: a live type and a buffer of `GxB_MAX_NAME_LEN`, which
        // GraphBLAS fills with a NUL-terminated name.
        let info = unsafe {
            sys::GrB_Type_get_String(
                self.element_type,
                name.as_mut_ptr(),
                sys::GxB_Option_Field::GrB_NAME as c_int,
            )
        };
        expect_success(info, "GrB_Type_get_String");
        // SAFETY: NUL-terminated within the buffer, per the above.
        unsafe { CStr::from_ptr(name.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }

    /// The elements' bytes: `len` elements, without any slack allocated
    /// past them.
    ///
    /// Not settled: a user-defined type's padding, and possibly the value
    /// slots of a bitmap matrix that hold no entry, may never have been
    /// written, and a `&[u8]` over unwritten memory is undefined behaviour
    /// in Rust. Matrices of built-in types in the sparse and hypersparse
    /// formats, which is what the engine saves, have neither.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        if self.data.is_null() {
            return &[];
        }
        let used = usize::try_from(self.len).expect("an array in memory fits in usize")
            * type_size(self.element_type);
        // SAFETY: GraphBLAS allocated at least `len` elements at `data`
        // and filled them; the borrow of `self` keeps the array alive.
        unsafe { std::slice::from_raw_parts(self.data.cast::<u8>(), used) }
    }

    /// An array of a built-in type, named as [`element_type_name`]
    /// reports it (`"GrB_UINT64"`; the C name `"uint64_t"` works too),
    /// holding `len` elements copied from the front of `bytes`.
    ///
    /// [`element_type_name`]: Self::element_type_name
    ///
    /// # Errors
    ///
    /// [`InvalidValue`](crate::ErrorKind::InvalidValue) when the name is
    /// not a built-in type or `bytes` holds fewer than `len` elements; out
    /// of memory.
    pub fn from_bytes(
        type_name: &str,
        len: u64,
        bytes: &[u8],
    ) -> Result<Self> {
        init::ensure_initialized()?;
        let invalid = |message: String| Error::from_info(GrB_Info::GrB_INVALID_VALUE, message);
        let name = CString::new(type_name)
            .map_err(|_| invalid("a type name has no NUL inside".to_owned()))?;
        let mut element_type = null_mut();
        // SAFETY: a valid out-pointer and a NUL-terminated name; GraphBLAS
        // compares at most `GxB_MAX_NAME_LEN` bytes, stopping at the NUL.
        check(unsafe { sys::GxB_Type_from_name(&raw mut element_type, name.as_ptr()) })?;
        if element_type.is_null() {
            return Err(invalid(format!("{type_name:?} is not a built-in type")));
        }
        // A Rust `bool` is 0 or 1, and GraphBLAS reads it back as stored:
        // the load check never looks at values.
        if element_type == <bool as GrbType>::grb_type()
            && let Some(stored) = usize::try_from(len).ok().and_then(|len| bytes.get(..len))
            && stored.iter().any(|&byte| byte > 1)
        {
            return Err(invalid(
                "a GrB_BOOL array holds a byte other than 0 or 1".to_owned(),
            ));
        }
        // SAFETY: a built-in type: any bit pattern is a valid value, but
        // for `bool`, whose bytes were just checked.
        unsafe { Self::copy_from(element_type, len, bytes) }
    }

    /// An array of `T`, holding `len` values copied from the front of
    /// `bytes`: for the values of a matrix of a user-defined type, whose
    /// name GraphBLAS cannot look up.
    ///
    /// # Safety
    ///
    /// Every `T`-sized chunk of those bytes is a valid `T`, as it is when
    /// they came from [`bytes`](Self::bytes) of a `T` array. Built-in types
    /// need no promise: [`from_bytes`](Self::from_bytes) is safe.
    ///
    /// # Errors
    ///
    /// As [`from_bytes`](Self::from_bytes).
    pub unsafe fn values_from_bytes<T: GrbType>(
        len: u64,
        bytes: &[u8],
    ) -> Result<Self> {
        init::ensure_initialized()?;
        // SAFETY: the caller's promise.
        unsafe { Self::copy_from(T::grb_type(), len, bytes) }
    }

    /// # Safety
    ///
    /// The bytes are valid values of `element_type`.
    unsafe fn copy_from(
        element_type: GrB_Type,
        len: u64,
        bytes: &[u8],
    ) -> Result<Self> {
        let used = usize::try_from(len)
            .ok()
            .and_then(|len| len.checked_mul(type_size(element_type)))
            .filter(|&used| used <= bytes.len())
            .ok_or_else(|| {
                Error::from_info(
                    GrB_Info::GrB_INVALID_VALUE,
                    format!("{} bytes hold fewer than {len} elements", bytes.len()),
                )
            })?;
        let mut array = Self {
            data: null_mut(),
            element_type,
            len,
            size: used as u64,
            handling: sys::GrB_Desc_Value::GrB_DEFAULT as c_int,
            _not_sync: PhantomData,
        };
        if used > 0 {
            let malloc = default_malloc()?;
            // SAFETY: GraphBLAS's malloc, asked for a non-zero size.
            let data = unsafe { malloc(used) };
            if data.is_null() {
                return Err(Error::from_info(GrB_Info::GrB_OUT_OF_MEMORY, String::new()));
            }
            // SAFETY: `data` holds `used` bytes, as does the front of
            // `bytes`; the two do not overlap.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast::<u8>(), used) };
            array.data = data;
        }
        Ok(array)
    }
}

/// `GxB_Matrix_Option_get_FP64`.
fn get_f64<T: GrbType>(
    matrix: &Matrix<T>,
    field: GxB_Option_Field,
) -> f64 {
    let mut value = 0.0;
    // SAFETY: a live matrix, a double-valued field and a valid out-pointer.
    let info =
        unsafe { sys::GxB_Matrix_Option_get_FP64(matrix.as_raw(), field as c_int, &raw mut value) };
    expect_success(info, "GxB_Matrix_Option_get_FP64");
    value
}

/// `GxB_Matrix_fprint` at `GxB_SILENT`: GraphBLAS's full check of a
/// matrix's structure, O(entries). It does not read the values.
fn check_content<T>(matrix: &Matrix<T>) -> Result<()>
where
    T: GrbType,
{
    // SAFETY: a live matrix; the name is a C string and nothing is printed
    // at `GxB_SILENT`, so no file is used.
    let info = unsafe {
        sys::GxB_Matrix_fprint(
            matrix.as_raw(),
            c"loaded".as_ptr(),
            sys::GxB_Print_Level::GxB_SILENT as c_int,
            null_mut(),
        )
    };
    if info == GrB_Info::GrB_SUCCESS {
        Ok(())
    } else {
        Err(Error::from_info(
            info,
            "the loaded content is not a valid matrix".to_owned(),
        ))
    }
}

/// GraphBLAS's own `malloc` (`GxB_MALLOC_FUNCTION`): an array it adopts
/// with `GrB_DEFAULT` handling is freed with the matching `free`.
fn default_malloc() -> Result<unsafe extern "C" fn(usize) -> *mut c_void> {
    let mut function: *mut c_void = null_mut();
    // SAFETY: a valid out-pointer; GraphBLAS writes its malloc there.
    check(unsafe {
        sys::GxB_Global_Option_get_FUNCTION(
            sys::GxB_Option_Field::GxB_MALLOC_FUNCTION as c_int,
            &raw mut function,
        )
    })?;
    assert!(!function.is_null(), "GraphBLAS has no malloc function");
    // SAFETY: GraphBLAS stores a `void *(*)(size_t)` in that field.
    Ok(unsafe {
        std::mem::transmute::<*mut c_void, unsafe extern "C" fn(usize) -> *mut c_void>(function)
    })
}

impl<T: GrbType> Matrix<T> {
    /// Move the content out into a [`Container`], in O(1). The matrix is
    /// left `0 x 0` with no entries; its type is kept.
    ///
    /// To save a matrix other threads read (a [`Frozen`](crate::Frozen)
    /// one), unload a copy: `frozen.read()?.dup()?.unload()`.
    ///
    /// # Errors
    ///
    /// Out of memory, while finishing pending work.
    pub fn unload(&mut self) -> Result<Container> {
        let container = Container::new()?;
        // SAFETY: a live matrix, written through `&mut self`, and a live
        // container that takes its arrays.
        check(unsafe {
            sys::GxB_unload_Matrix_into_Container(self.as_raw(), container.raw, null_mut())
        })?;
        Ok(container)
    }

    /// Replace this matrix's content with a container's, after checking the
    /// whole of it. The matrix keeps its settings: sparsity control,
    /// index-width hints, hyper and bitmap switches.
    ///
    /// The check is `GxB_Matrix_fprint` at `GxB_SILENT`, O(entries), which
    /// `GxB_load_Matrix_from_Container` leaves to the caller: every index
    /// in range and, row by row, strictly increasing; the offsets, the
    /// hyper list and the bitmap. Content marked jumbled is checked, sorted
    /// and checked again, since the check of a jumbled matrix lets a
    /// repeated column through. Values are not read; `bool` values are
    /// checked by [`Array::from_bytes`]. Whether this check is worth its
    /// cost on every load is still to be decided.
    ///
    /// The values must be of `T`'s type. On any error the container is
    /// freed and the matrix is unchanged.
    ///
    /// # Errors
    ///
    /// [`DomainMismatch`](crate::ErrorKind::DomainMismatch) for values of
    /// another type; [`InvalidValue`](crate::ErrorKind::InvalidValue) when
    /// the header and the arrays disagree in size;
    /// [`InvalidObject`](crate::ErrorKind::InvalidObject) when the check
    /// finds an index out of range or out of order; out of memory.
    pub fn load(
        &mut self,
        container: Container,
    ) -> Result<()> {
        let jumbled = container.header().jumbled;
        let mut loaded = Self::loaded(container)?;
        check_content(&loaded)?;
        if jumbled {
            // The check lets a jumbled matrix through with a column listed
            // twice in a row (it only refuses one repeated at once).
            // Sorting removes no duplicate, and once sorted the check
            // refuses any column not strictly after the one before.
            loaded.wait(WaitMode::Materialize)?;
            check_content(&loaded)?;
        }
        loaded.keep_settings_of(self)?;
        *self = loaded;
        Ok(())
    }

    /// Give `self` the settings `old` had: GraphBLAS's own load keeps a
    /// matrix's settings, and the content arrives in a new matrix.
    fn keep_settings_of(
        &mut self,
        old: &Self,
    ) -> Result<()> {
        for field in [
            GxB_Option_Field::GxB_ROWINDEX_INTEGER_HINT,
            GxB_Option_Field::GxB_COLINDEX_INTEGER_HINT,
            GxB_Option_Field::GxB_OFFSET_INTEGER_HINT,
            GxB_Option_Field::GxB_SPARSITY_CONTROL,
        ] {
            // Only what differs: setting a control, even to its value,
            // makes GraphBLAS re-choose the format now, which its own load
            // does not.
            let value = handle::get_i32(old.as_raw(), field);
            if handle::get_i32(self.as_raw(), field) != value {
                handle::set_i32(self.as_raw(), field, value)?;
            }
        }
        for field in [
            GxB_Option_Field::GxB_HYPER_SWITCH,
            GxB_Option_Field::GxB_BITMAP_SWITCH,
        ] {
            let (value, current) = (get_f64(old, field), get_f64(self, field));
            #[allow(
                clippy::float_cmp,
                reason = "copied, not computed: equal means the same bits"
            )]
            if current != value {
                // SAFETY: a live matrix and a double-valued field.
                check(unsafe {
                    sys::GxB_Matrix_Option_set_FP64(self.as_raw(), field as c_int, value)
                })?;
            }
        }
        Ok(())
    }

    /// [`load`](Self::load) without the O(entries) check.
    ///
    /// # Safety
    ///
    /// The content is a valid matrix: every index in range and, unless the
    /// header says jumbled, in order. It is when the container came from
    /// [`unload`](Self::unload) in this process, unchanged.
    ///
    /// # Errors
    ///
    /// As [`load`](Self::load), less the check.
    pub unsafe fn load_unchecked(
        &mut self,
        container: Container,
    ) -> Result<()> {
        let mut loaded = Self::loaded(container)?;
        loaded.keep_settings_of(self)?;
        *self = loaded;
        Ok(())
    }

    /// A new matrix holding the container's content, of `T`'s type.
    fn loaded(container: Container) -> Result<Self> {
        if !handle::has_type(container.part(Part::Values), T::grb_type()) {
            return Err(Error::from_info(
                GrB_Info::GrB_DOMAIN_MISMATCH,
                format!("the values are not of type {}", T::NAME),
            ));
        }
        let loaded = Self::new(0, 0)?;
        // SAFETY: a live matrix nothing else references, and a live
        // container whose arrays it takes.
        check(unsafe {
            sys::GxB_load_Matrix_from_Container(loaded.as_raw(), container.raw, null_mut())
        })?;
        // Empty now, or holding what a failed load left: freed either way.
        drop(container);
        Ok(loaded)
    }
}
