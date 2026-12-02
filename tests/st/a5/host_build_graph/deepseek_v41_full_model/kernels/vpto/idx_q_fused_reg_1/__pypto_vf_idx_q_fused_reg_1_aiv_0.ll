; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <256 x i1> @llvm.hivm.pnot.z(<256 x i1>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare { <64 x float>, <64 x float> } @llvm.hivm.vdintlv.v64f32(<64 x float>, <64 x float>)

declare <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float>, <256 x i1>)

declare { <64 x float>, <64 x float> } @llvm.hivm.vintlv.v64f32(<64 x float>, <64 x float>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsub.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32>, <64 x i32>)

declare <64 x i32> @llvm.hivm.vmax.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare { <64 x i32>, <64 x i32> } @llvm.hivm.vdintlv.v64i32(<64 x i32>, <64 x i32>)

declare <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vmin.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v256i8(<256 x i8>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_idx_q_fused_reg_1_aiv_0(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2) #0 {
  %4 = getelementptr float, ptr addrspace(6) %0, i64 1600
  %5 = getelementptr float, ptr addrspace(6) %0, i64 3680
  %6 = getelementptr i32, ptr addrspace(6) %0, i64 1024
  br label %7

7:                                                ; preds = %aivscope.latch, %3
  %8 = phi i64 [ %154, %aivscope.latch ], [ 0, %3 ]
  %9 = icmp slt i64 %8, 1
  br i1 %9, label %10, label %155

10:                                               ; preds = %7
  %11 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %12 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %13 = call <256 x i1> @llvm.hivm.pset.b32(i32 7)
  %14 = call <256 x i1> @llvm.hivm.pset.b32(i32 1)
  %15 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 1, <256 x i1> %11, i32 1)
  %16 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %11, i32 1)
  %17 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 1, <256 x i1> %11, i32 1)
  %18 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 2, <256 x i1> %11, i32 1)
  %19 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 7, <256 x i1> %11, i32 1)
  %20 = call <256 x i1> @llvm.hivm.pnot.z(<256 x i1> %13, <256 x i1> %11)
  %21 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0x3838000000000000, <256 x i1> %11, i32 1)
  %22 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 254, <256 x i1> %11, i32 1)
  %23 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 2.500000e-01, <256 x i1> %11, i32 1)
  %24 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 7.500000e-01, <256 x i1> %11, i32 1)
  %25 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 8, <256 x i1> %11, i32 1)
  %26 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %12, <64 x i32> %15, <256 x i1> %11)
  %27 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %26, i16 5, <256 x i1> %11)
  br label %28

28:                                               ; preds = %31, %10
  %29 = phi i64 [ %152, %31 ], [ 0, %10 ]
  %30 = icmp slt i64 %29, %2
  br i1 %30, label %31, label %153

31:                                               ; preds = %28
  %32 = mul i64 %29, 128
  %33 = add i64 %32, 64
  %34 = mul i64 %29, 32
  %35 = mul i64 %33, 4
  %36 = getelementptr i8, ptr addrspace(6) %1, i64 %35
  %37 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %36, i32 0, i32 0, i32 0)
  %38 = mul i64 %34, 4
  %39 = getelementptr i8, ptr addrspace(6) %4, i64 %38
  %40 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %39, i32 0, i32 0, i32 0)
  %41 = mul i64 %34, 4
  %42 = getelementptr i8, ptr addrspace(6) %5, i64 %41
  %43 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %42, i32 0, i32 0, i32 0)
  %44 = mul i64 %32, 4
  %45 = getelementptr i8, ptr addrspace(6) %1, i64 %44
  %46 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %45, i32 0, i32 0, i32 0)
  %47 = mul i64 %29, 64
  %48 = mul i64 %29, 8
  %49 = call { <64 x float>, <64 x float> } @llvm.hivm.vdintlv.v64f32(<64 x float> %37, <64 x float> %37)
  %50 = extractvalue { <64 x float>, <64 x float> } %49, 0
  %51 = extractvalue { <64 x float>, <64 x float> } %49, 1
  %52 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %46, <256 x i1> %11)
  %53 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %50, <64 x float> %40, <256 x i1> %13)
  %54 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %50, <64 x float> %43, <256 x i1> %13)
  %55 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %51, <64 x float> %43, <256 x i1> %13)
  %56 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %51, <64 x float> %40, <256 x i1> %13)
  %57 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %53, <64 x float> %55, <256 x i1> %11)
  %58 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %54, <64 x float> %56, <256 x i1> %11)
  %59 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %52, <256 x i1> %13)
  %60 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %52, <256 x i1> %20)
  %61 = call { <64 x float>, <64 x float> } @llvm.hivm.vintlv.v64f32(<64 x float> %57, <64 x float> %58)
  %62 = extractvalue { <64 x float>, <64 x float> } %61, 0
  %63 = extractvalue { <64 x float>, <64 x float> } %61, 1
  %64 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %59, <256 x i1> %11, i32 1)
  %65 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %60, <256 x i1> %11, i32 1)
  %66 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %62, <256 x i1> %11)
  %67 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %65, <64 x float> %64, <256 x i1> %20)
  %68 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %66, <256 x i1> %13)
  %69 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %66, <256 x i1> %20)
  %70 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %67, <64 x float> %21, <256 x i1> %11)
  %71 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %68, <256 x i1> %11, i32 1)
  %72 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %69, <256 x i1> %11, i32 1)
  %73 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %70, float 0x3FC5555560000000, <256 x i1> %11)
  %74 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %72, <64 x float> %71, <256 x i1> %20)
  %75 = bitcast <64 x float> %73 to <64 x i32>
  %76 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %75, i32 8388607, <256 x i1> %11)
  %77 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %74, <64 x float> %21, <256 x i1> %11)
  %78 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %76, i16 23, <256 x i1> %11)
  %79 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %77, float 0x3FC5555560000000, <256 x i1> %11)
  %80 = call <64 x i32> @llvm.hivm.vsub.s.x.v64i32(<64 x i32> %22, <64 x i32> %78, <256 x i1> %11)
  %81 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %78, <64 x i32> %27)
  %82 = bitcast <64 x float> %79 to <64 x i32>
  %83 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %82, i32 8388607, <256 x i1> %11)
  %84 = call <64 x i32> @llvm.hivm.vmax.s.x.v64i32(<64 x i32> %80, <64 x i32> %16, <256 x i1> %11)
  %85 = call { <64 x i32>, <64 x i32> } @llvm.hivm.vdintlv.v64i32(<64 x i32> %81, <64 x i32> %81)
  %86 = extractvalue { <64 x i32>, <64 x i32> } %85, 0
  %87 = extractvalue { <64 x i32>, <64 x i32> } %85, 1
  %88 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %83, i16 23, <256 x i1> %11)
  %89 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %84, i16 23, <256 x i1> %11)
  %90 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %87, i16 8, <256 x i1> %11)
  %91 = call <64 x i32> @llvm.hivm.vsub.s.x.v64i32(<64 x i32> %22, <64 x i32> %88, <256 x i1> %11)
  %92 = bitcast <64 x i32> %89 to <64 x float>
  %93 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %46, <64 x float> %92, <256 x i1> %11)
  %94 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %88, <64 x i32> %27)
  %95 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %86, <64 x i32> %90, <256 x i1> %11)
  %96 = call <64 x i32> @llvm.hivm.vmax.s.x.v64i32(<64 x i32> %91, <64 x i32> %16, <256 x i1> %11)
  %97 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %93, <256 x i1> %11)
  %98 = bitcast <64 x float> %93 to <64 x i32>
  %99 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %98, i16 28, <256 x i1> %11)
  %100 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %96, i16 23, <256 x i1> %11)
  %101 = bitcast <64 x float> %97 to <64 x i32>
  %102 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %101, i32 2097152, <256 x i1> %11)
  %103 = call { <64 x i32>, <64 x i32> } @llvm.hivm.vdintlv.v64i32(<64 x i32> %94, <64 x i32> %94)
  %104 = extractvalue { <64 x i32>, <64 x i32> } %103, 0
  %105 = extractvalue { <64 x i32>, <64 x i32> } %103, 1
  %106 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %99, <64 x i32> %25, <256 x i1> %11)
  %107 = bitcast <64 x i32> %100 to <64 x float>
  %108 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %62, <64 x float> %107, <256 x i1> %11)
  %109 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %102, i16 22, <256 x i1> %11)
  %110 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %105, i16 8, <256 x i1> %11)
  %111 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %108, <256 x i1> %11)
  %112 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %109, i32 -252, <256 x i1> %11)
  %113 = bitcast <64 x float> %108 to <64 x i32>
  %114 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %113, i16 28, <256 x i1> %11)
  %115 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %104, <64 x i32> %110, <256 x i1> %11)
  %116 = bitcast <64 x float> %111 to <64 x i32>
  %117 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %116, i32 2097152, <256 x i1> %11)
  %118 = call <64 x i32> @llvm.hivm.vmax.s.x.v64i32(<64 x i32> %112, <64 x i32> %18, <256 x i1> %11)
  %119 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %115, i16 16, <256 x i1> %11)
  %120 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %114, <64 x i32> %25, <256 x i1> %11)
  %121 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %117, i16 22, <256 x i1> %11)
  %122 = call <64 x i32> @llvm.hivm.vmin.s.x.v64i32(<64 x i32> %118, <64 x i32> %19, <256 x i1> %11)
  %123 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %95, <64 x i32> %119, <256 x i1> %11)
  %124 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %121, i32 -252, <256 x i1> %11)
  %125 = call <64 x i32> @llvm.hivm.vmax.s.x.v64i32(<64 x i32> %124, <64 x i32> %18, <256 x i1> %11)
  %126 = call <64 x i32> @llvm.hivm.vmin.s.x.v64i32(<64 x i32> %125, <64 x i32> %19, <256 x i1> %11)
  %127 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64f32(<64 x float> %97, <64 x float> %23, <256 x i1> %11)
  %128 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %17, <64 x i32> %16, <256 x i1> %127)
  %129 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64f32(<64 x float> %97, <64 x float> %24, <256 x i1> %11)
  %130 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %122, <64 x i32> %128, <256 x i1> %129)
  %131 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %130, <64 x i32> %106, <256 x i1> %11)
  %132 = call { <64 x i32>, <64 x i32> } @llvm.hivm.vdintlv.v64i32(<64 x i32> %131, <64 x i32> %131)
  %133 = extractvalue { <64 x i32>, <64 x i32> } %132, 0
  %134 = extractvalue { <64 x i32>, <64 x i32> } %132, 1
  %135 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %134, i16 4, <256 x i1> %11)
  %136 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %133, <64 x i32> %135, <256 x i1> %11)
  %137 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64f32(<64 x float> %111, <64 x float> %23, <256 x i1> %11)
  %138 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %17, <64 x i32> %16, <256 x i1> %137)
  %139 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64f32(<64 x float> %111, <64 x float> %24, <256 x i1> %11)
  %140 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %126, <64 x i32> %138, <256 x i1> %139)
  %141 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %140, <64 x i32> %120, <256 x i1> %11)
  %142 = call { <64 x i32>, <64 x i32> } @llvm.hivm.vdintlv.v64i32(<64 x i32> %141, <64 x i32> %141)
  %143 = extractvalue { <64 x i32>, <64 x i32> } %142, 0
  %144 = extractvalue { <64 x i32>, <64 x i32> } %142, 1
  %145 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %144, i16 4, <256 x i1> %11)
  %146 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %143, <64 x i32> %145, <256 x i1> %11)
  %147 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %136, <64 x i32> %146, <256 x i1> %13)
  %148 = bitcast <64 x i32> %147 to <256 x i8>
  %149 = getelementptr i8, ptr addrspace(6) %0, i64 %47
  call void @llvm.hivm.vstsx1.v256i8(<256 x i8> %148, ptr addrspace(6) %149, i32 0, i32 12, i32 0, <256 x i1> %11)
  %150 = mul i64 %48, 4
  %151 = getelementptr i8, ptr addrspace(6) %6, i64 %150
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %123, ptr addrspace(6) %151, i32 0, i32 2, i32 0, <256 x i1> %14)
  %152 = add i64 %29, 1
  br label %28

153:                                              ; preds = %28
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %153
  %154 = add i64 %8, 1
  br label %7, !llvm.loop !1

155:                                              ; preds = %7
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
