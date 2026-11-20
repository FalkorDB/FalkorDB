//! The mask and the descriptor, as data.
//!
//! GraphBLAS spreads one decision over two C arguments: the mask handle, and
//! the `GrB_MASK_STRUCTURE` / `GrB_MASK_COMP` bits of the descriptor. Leaving
//! the bits out gives a *valued* mask, which reads the mask's stored values
//! and treats a stored `false` as "not in the mask". Here the two travel
//! together: [`Mask`] names its mode, and the descriptor bits are derived
//! from it inside the crate.

use std::{marker::PhantomData, ptr::null_mut};

use crate::{
    handle::RawHandle,
    matrix::Matrix,
    operand::Itself,
    sealed::{Handle, Token},
    sys::{self, GrB_Desc_Field, GrB_Descriptor, GrB_Matrix, GrB_Vector},
    types::{BuiltinType, GrbType},
    vector::Vector,
};

/// A mask source: a borrowed handle, or the output itself (`C<C> = ...`).
/// Produced only by [`AsMask::mask_ref`]; not part of the API.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct MaskRef<'a, R> {
    source: Source<R>,
    _life: PhantomData<&'a ()>,
}

#[derive(Clone, Copy)]
enum Source<R> {
    Handle(R),
    Itself,
}

impl<R> MaskRef<'_, R> {
    const fn handle(handle: R) -> Self {
        Self {
            source: Source::Handle(handle),
            _life: PhantomData,
        }
    }
}

/// What a *structural* mask can be made from: a borrowed matrix or vector of
/// any element type, [`Itself`], or [`AsBool`] of either. Sealed.
pub trait AsMask<'a, R>: Handle {
    #[doc(hidden)]
    fn mask_ref(
        self,
        _: Token,
    ) -> MaskRef<'a, R>;
}

impl<'a, T: GrbType> AsMask<'a, GrB_Matrix> for &'a Matrix<T> {
    fn mask_ref(
        self,
        _: Token,
    ) -> MaskRef<'a, GrB_Matrix> {
        MaskRef::handle(self.as_raw())
    }
}

impl<'a, T: GrbType> AsMask<'a, GrB_Vector> for &'a Vector<T> {
    fn mask_ref(
        self,
        _: Token,
    ) -> MaskRef<'a, GrB_Vector> {
        MaskRef::handle(self.as_raw())
    }
}

impl<R> AsMask<'_, R> for Itself {
    fn mask_ref(
        self,
        _: Token,
    ) -> MaskRef<'static, R> {
        MaskRef {
            source: Source::Itself,
            _life: PhantomData,
        }
    }
}

/// Use a non-`bool` matrix or vector as a *valued* mask, letting GraphBLAS
/// read each stored value as `value != 0`.
///
/// Does no work: it only records, at the call site, that the cast was asked
/// for. Built-in element types only; GraphBLAS cannot cast a user-defined
/// type to `bool`.
///
/// ```ignore
/// mxm(&mut c, Mask::valued(AsBool(&counts)), NoAccum, &PLUS_TIMES_UINT64, &a, &b, Desc::NONE)?;
/// ```
#[derive(Clone, Copy, Debug)]
pub struct AsBool<M>(pub M);

impl<M> Handle for AsBool<M> {}

impl<'a, T: BuiltinType> AsMask<'a, GrB_Matrix> for AsBool<&'a Matrix<T>> {
    fn mask_ref(
        self,
        _: Token,
    ) -> MaskRef<'a, GrB_Matrix> {
        self.0.mask_ref(Token)
    }
}

impl<'a, T: BuiltinType> AsMask<'a, GrB_Vector> for AsBool<&'a Vector<T>> {
    fn mask_ref(
        self,
        _: Token,
    ) -> MaskRef<'a, GrB_Vector> {
        self.0.mask_ref(Token)
    }
}

/// What a *valued* mask can be made from: a `bool` matrix or vector, or
/// [`AsBool`] of a built-in-typed one. Sealed.
///
/// GraphBLAS would cast any built-in type to `bool`; that is an implicit
/// cast, which this crate refuses everywhere, so a non-`bool` valued mask is
/// spelled `AsBool(&m)`. A structural mask takes any element type and needs
/// no such bound. [`Itself`] is not a valued mask either, since its element
/// type is not known here.
pub trait ValuedMask<'a, R>: AsMask<'a, R> {}
impl<'a> ValuedMask<'a, GrB_Matrix> for &'a Matrix<bool> {}
impl<'a> ValuedMask<'a, GrB_Vector> for &'a Vector<bool> {}
impl<'a, T: BuiltinType> ValuedMask<'a, GrB_Matrix> for AsBool<&'a Matrix<T>> {}
impl<'a, T: BuiltinType> ValuedMask<'a, GrB_Vector> for AsBool<&'a Vector<T>> {}

/// The mask of an operation, with its mode spelled out.
///
/// Built only through [`Mask::NONE`] and the four constructors, so that a
/// valued mask is always one [`ValuedMask`] accepts. [`replace`](Self::replace)
/// adds `GrB_REPLACE`, which is about the mask: what happens outside it.
#[derive(Clone, Copy)]
pub struct Mask<'a, R = GrB_Matrix> {
    mode: MaskMode,
    source: Option<MaskRef<'a, R>>,
}

impl<'a, R> Mask<'a, R> {
    /// No mask: every position of the output is written.
    pub const NONE: Self = Self {
        mode: MaskMode::NONE,
        source: None,
    };

    /// `C<M>` structural: positions where `m` has an entry; `m` may hold
    /// any type, or be [`Itself`].
    pub fn structural<M: AsMask<'a, R>>(m: M) -> Self {
        Self::of(m.mask_ref(Token), true, false)
    }

    /// `C<!M>` structural: positions where `m` has no entry.
    pub fn structural_complement<M: AsMask<'a, R>>(m: M) -> Self {
        Self::of(m.mask_ref(Token), true, true)
    }

    /// `C<M>` valued: positions where the `bool` mask stores `true`.
    pub fn valued<M: ValuedMask<'a, R>>(m: M) -> Self {
        Self::of(m.mask_ref(Token), false, false)
    }

    /// `C<!M>` valued: positions where the `bool` mask stores nothing or
    /// `false`.
    pub fn valued_complement<M: ValuedMask<'a, R>>(m: M) -> Self {
        Self::of(m.mask_ref(Token), false, true)
    }

    const fn of(
        source: MaskRef<'a, R>,
        structural: bool,
        complement: bool,
    ) -> Self {
        Self {
            mode: MaskMode {
                replace: false,
                structural,
                complement,
            },
            source: Some(source),
        }
    }

    /// `GrB_REPLACE`: delete every entry of the output outside the mask,
    /// instead of keeping it. With [`Mask::NONE`] every position is inside,
    /// so it changes nothing.
    #[must_use]
    pub const fn replace(mut self) -> Self {
        self.mode.replace = true;
        self
    }

    /// The raw mask handle to pass, given the output's; null for `NONE`.
    pub(crate) fn raw(
        &self,
        output: R,
    ) -> R
    where
        R: RawHandle,
    {
        match self.source {
            None => R::null(),
            Some(MaskRef {
                source: Source::Handle(handle),
                ..
            }) => handle,
            Some(MaskRef {
                source: Source::Itself,
                ..
            }) => output,
        }
    }

    /// The descriptor bits this mask implies.
    pub(crate) const fn mode(&self) -> MaskMode {
        self.mode
    }
}

/// The `R`, `S` and `C` descriptor bits, derived from a [`Mask`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaskMode {
    pub(crate) replace: bool,
    pub(crate) structural: bool,
    pub(crate) complement: bool,
}

impl MaskMode {
    /// No mask bits: what an operation without a mask argument passes.
    pub(crate) const NONE: Self = Self {
        replace: false,
        structural: false,
        complement: false,
    };
}

/// Hints about how an operation runs, as opposed to settings of one of its
/// arguments. None is offered yet: pass [`Desc::NONE`].
///
/// A C descriptor mixes the two. Here each setting about an argument
/// travels with it: the mask's mode and `GrB_REPLACE` are on [`Mask`], a
/// transposed input is `a.t()`. What is left for `Desc` are hints such as
/// `GxB_AxB_METHOD` and `GxB_SORT`. It is `#[non_exhaustive]`, and the
/// crate builds the C descriptor itself, so a hint can be added later
/// without breaking a caller, and a field GraphBLAS adds stays at its
/// default (the behaviour before it existed) until this crate sets it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Desc {}

impl Desc {
    /// No hints: GraphBLAS chooses.
    pub const NONE: Self = Self {};
}

/// Which of the operation's matrix inputs it reads transposed, by slot:
/// `GrB_INP0` and `GrB_INP1`. Derived from the operands; `default()` for
/// an operation with no matrix input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Transposes {
    pub(crate) first: bool,
    pub(crate) second: bool,
}

impl Transposes {
    /// An operation whose one matrix input is `GrB_INP0`.
    pub(crate) const fn first(first: bool) -> Self {
        Self {
            first,
            second: false,
        }
    }

    /// An operation with two matrix inputs, in slot order.
    pub(crate) const fn both(
        first: bool,
        second: bool,
    ) -> Self {
        Self { first, second }
    }
}

/// Where each field of a C descriptor is set from. It names every field,
/// with no catch-all, so moving the pin to a GraphBLAS that adds one stops
/// the build here until someone decides which argument the field belongs
/// to, or that it stays at its default.
#[allow(dead_code, reason = "a check the compiler runs; never called")]
const fn set_from(field: GrB_Desc_Field) -> &'static str {
    match field {
        GrB_Desc_Field::GrB_OUTP => "Mask::replace",
        GrB_Desc_Field::GrB_MASK => "the Mask constructors",
        GrB_Desc_Field::GrB_INP0 | GrB_Desc_Field::GrB_INP1 => "t() on the input",
        GrB_Desc_Field::GxB_AxB_METHOD | GrB_Desc_Field::GxB_SORT => {
            "default: a Desc hint, none offered yet"
        }
        GrB_Desc_Field::GxB_COMPRESSION => "default: serialization is not wrapped",
        GrB_Desc_Field::GxB_IMPORT => "default: historical, unused",
        GrB_Desc_Field::GxB_ROWINDEX_LIST
        | GrB_Desc_Field::GxB_COLINDEX_LIST
        | GrB_Desc_Field::GxB_VALUE_LIST => "default: the `_Vector` index calls are not wrapped",
    }
}

/// The built-in `GrB_DESC_*` for an operation's mask mode and transposed
/// inputs; null for the all-default combination, which is what the C API
/// takes for "no descriptor". Never allocates: `Desc` has no hint yet that
/// a built-in descriptor cannot express.
pub fn descriptor(
    mode: MaskMode,
    transposes: Transposes,
    hints: Desc,
) -> GrB_Descriptor {
    let Desc {} = hints;
    // The built-in names spell the bits in the order R, S, C, T0, T1.
    // SAFETY: by-value reads of handles `GrB_init` set and nothing writes
    // afterwards.
    unsafe {
        match (
            mode.replace,
            mode.structural,
            mode.complement,
            transposes.first,
            transposes.second,
        ) {
            (false, false, false, false, false) => null_mut(),
            (false, false, false, false, true) => sys::GrB_DESC_T1,
            (false, false, false, true, false) => sys::GrB_DESC_T0,
            (false, false, false, true, true) => sys::GrB_DESC_T0T1,
            (false, false, true, false, false) => sys::GrB_DESC_C,
            (false, false, true, false, true) => sys::GrB_DESC_CT1,
            (false, false, true, true, false) => sys::GrB_DESC_CT0,
            (false, false, true, true, true) => sys::GrB_DESC_CT0T1,
            (false, true, false, false, false) => sys::GrB_DESC_S,
            (false, true, false, false, true) => sys::GrB_DESC_ST1,
            (false, true, false, true, false) => sys::GrB_DESC_ST0,
            (false, true, false, true, true) => sys::GrB_DESC_ST0T1,
            (false, true, true, false, false) => sys::GrB_DESC_SC,
            (false, true, true, false, true) => sys::GrB_DESC_SCT1,
            (false, true, true, true, false) => sys::GrB_DESC_SCT0,
            (false, true, true, true, true) => sys::GrB_DESC_SCT0T1,
            (true, false, false, false, false) => sys::GrB_DESC_R,
            (true, false, false, false, true) => sys::GrB_DESC_RT1,
            (true, false, false, true, false) => sys::GrB_DESC_RT0,
            (true, false, false, true, true) => sys::GrB_DESC_RT0T1,
            (true, false, true, false, false) => sys::GrB_DESC_RC,
            (true, false, true, false, true) => sys::GrB_DESC_RCT1,
            (true, false, true, true, false) => sys::GrB_DESC_RCT0,
            (true, false, true, true, true) => sys::GrB_DESC_RCT0T1,
            (true, true, false, false, false) => sys::GrB_DESC_RS,
            (true, true, false, false, true) => sys::GrB_DESC_RST1,
            (true, true, false, true, false) => sys::GrB_DESC_RST0,
            (true, true, false, true, true) => sys::GrB_DESC_RST0T1,
            (true, true, true, false, false) => sys::GrB_DESC_RSC,
            (true, true, true, false, true) => sys::GrB_DESC_RSCT1,
            (true, true, true, true, false) => sys::GrB_DESC_RSCT0,
            (true, true, true, true, true) => sys::GrB_DESC_RSCT0T1,
        }
    }
}
