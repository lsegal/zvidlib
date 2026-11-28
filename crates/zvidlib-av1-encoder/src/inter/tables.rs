//! The specification's default CDFs (§6.8.2 `init_non_coeff_cdfs`) for the inter-frame symbols
//! this encoder writes, in the increasing form [`crate::symbol::SymbolEncoder`] takes. Inter frames
//! code with `disable_cdf_update = 1` and `primary_ref_frame = PRIMARY_REF_NONE`, so these tables
//! are the CDFs every symbol of every inter frame is coded with.

/// `Default_Is_Inter_Cdf`, by context.
pub(super) static IS_INTER: [[u16; 2]; 4] = [
    [806, 32768],
    [16662, 32768],
    [20186, 32768],
    [26538, 32768],
];

/// `Default_Single_Ref_Cdf`, by context and then by `single_ref_p1` through `single_ref_p6`.
pub(super) static SINGLE_REF: [[[u16; 2]; 6]; 3] = [
    [
        [4897, 32768],
        [1555, 32768],
        [4236, 32768],
        [8650, 32768],
        [904, 32768],
        [1444, 32768],
    ],
    [
        [16973, 32768],
        [16751, 32768],
        [19647, 32768],
        [24773, 32768],
        [11014, 32768],
        [15087, 32768],
    ],
    [
        [29744, 32768],
        [30279, 32768],
        [31194, 32768],
        [31895, 32768],
        [26875, 32768],
        [30304, 32768],
    ],
];

/// `Default_New_Mv_Cdf`, by `NewMvContext`.
pub(super) static NEW_MV: [[u16; 2]; 6] = [
    [24035, 32768],
    [16630, 32768],
    [15339, 32768],
    [8386, 32768],
    [12222, 32768],
    [4676, 32768],
];

/// `Default_Zero_Mv_Cdf`, by `ZeroMvContext`.
pub(super) static ZERO_MV: [[u16; 2]; 2] = [[2175, 32768], [1054, 32768]];

/// `Default_Ref_Mv_Cdf`, by `RefMvContext`.
pub(super) static REF_MV: [[u16; 2]; 6] = [
    [23974, 32768],
    [24188, 32768],
    [17848, 32768],
    [28622, 32768],
    [24312, 32768],
    [19923, 32768],
];

/// `Default_Drl_Mode_Cdf`, by `DrlCtxStack` entry.
pub(super) static DRL_MODE: [[u16; 2]; 3] = [[13104, 32768], [24560, 32768], [18945, 32768]];

/// `Default_Mv_Joint_Cdf`.
pub(super) static MV_JOINT: [u16; 4] = [4096, 11264, 19328, 32768];

/// `Default_Mv_Class_Cdf`; both components start from the same table.
pub(super) static MV_CLASS: [u16; 11] = [
    28672, 30976, 31858, 32320, 32551, 32656, 32740, 32757, 32762, 32767, 32768,
];

/// `Default_Mv_Class0_Bit_Cdf`.
pub(super) static MV_CLASS0_BIT: [u16; 2] = [27648, 32768];

/// `Default_Mv_Class0_Fr_Cdf`, by `mv_class0_bit`.
pub(super) static MV_CLASS0_FR: [[u16; 4]; 2] =
    [[16384, 24576, 26624, 32768], [12288, 21248, 24128, 32768]];

/// `Default_Mv_Fr_Cdf`.
pub(super) static MV_FR: [u16; 4] = [8192, 17408, 21248, 32768];

/// `Default_Mv_Sign_Cdf`.
pub(super) static MV_SIGN: [u16; 2] = [16384, 32768];

/// `Default_Mv_Bit_Cdf`, by bit position.
pub(super) static MV_BIT: [[u16; 2]; 10] = [
    [17408, 32768],
    [17920, 32768],
    [18944, 32768],
    [20480, 32768],
    [22528, 32768],
    [24576, 32768],
    [28672, 32768],
    [29952, 32768],
    [29952, 32768],
    [30720, 32768],
];
