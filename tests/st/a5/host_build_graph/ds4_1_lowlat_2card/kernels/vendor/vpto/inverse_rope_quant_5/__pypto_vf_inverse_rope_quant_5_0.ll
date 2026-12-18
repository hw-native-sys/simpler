; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadd.u.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsub.u.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.gt.u.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32>, <64 x i32>)

declare <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vld.vst()

declare void @llvm.hivm.mem.bar.vv.all()

declare void @llvm.hivm.mem.bar.vst.vld()

define void @__pypto_vf_inverse_rope_quant_5_0(ptr addrspace(6) %0, i32 %1) #0 {
  %3 = getelementptr float, ptr addrspace(6) %0, i64 6144
  %4 = getelementptr bfloat, ptr addrspace(6) %0, i64 4096
  br label %5

5:                                                ; preds = %aivscope.latch, %2
  %6 = phi i64 [ %262, %aivscope.latch ], [ 0, %2 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %263

8:                                                ; preds = %5
  %9 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %10 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %11 = sext i32 %1 to i64
  %12 = sdiv i64 %11, 8
  %13 = mul i64 %12, 8
  %14 = icmp ne i64 %11, %13
  %15 = icmp slt i64 %11, 0
  %16 = icmp ne i1 %15, false
  %17 = and i1 %14, %16
  %18 = add i64 %12, -1
  %19 = select i1 %17, i64 %18, i64 %12
  %20 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %21 = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %10, i16 1, <256 x i1> %9)
  %22 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 1, <256 x i1> %9, i32 1)
  %23 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %21, i16 1, <256 x i1> %9)
  %24 = call <64 x i32> @llvm.hivm.vadd.u.x.v64i32(<64 x i32> %10, <64 x i32> %22, <256 x i1> %9)
  %25 = call <64 x i32> @llvm.hivm.vsub.u.x.v64i32(<64 x i32> %10, <64 x i32> %23, <256 x i1> %9)
  %26 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %25, i16 1, <256 x i1> %9)
  %27 = call <64 x i32> @llvm.hivm.vsub.u.x.v64i32(<64 x i32> %24, <64 x i32> %26, <256 x i1> %9)
  %28 = call <256 x i1> @llvm.hivm.vcmp.gt.u.z.v64i32(<64 x i32> %27, <64 x i32> %10, <256 x i1> %9)
  br label %29

29:                                               ; preds = %32, %8
  %30 = phi i64 [ %225, %32 ], [ 0, %8 ]
  %31 = icmp slt i64 %30, %19
  br i1 %31, label %32, label %226

32:                                               ; preds = %29
  %33 = mul i64 %30, 4096
  %34 = add i64 %33, 448
  %35 = mul i64 %30, 8
  %36 = add i64 %35, 1
  %37 = mul i64 %36, 512
  %38 = add i64 %37, 448
  %39 = add i64 %35, 2
  %40 = mul i64 %39, 512
  %41 = add i64 %40, 448
  %42 = add i64 %35, 3
  %43 = mul i64 %42, 512
  %44 = add i64 %43, 448
  %45 = add i64 %35, 4
  %46 = mul i64 %45, 512
  %47 = add i64 %46, 448
  %48 = add i64 %35, 5
  %49 = mul i64 %48, 512
  %50 = add i64 %49, 448
  %51 = add i64 %35, 6
  %52 = mul i64 %51, 512
  %53 = add i64 %52, 448
  %54 = add i64 %35, 7
  %55 = mul i64 %54, 512
  %56 = add i64 %55, 448
  %57 = mul i64 %34, 2
  %58 = getelementptr i8, ptr addrspace(6) %4, i64 %57
  %59 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %58, i32 0, i32 14, i32 0)
  %60 = mul i64 %38, 2
  %61 = getelementptr i8, ptr addrspace(6) %4, i64 %60
  %62 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %61, i32 0, i32 14, i32 0)
  %63 = mul i64 %41, 2
  %64 = getelementptr i8, ptr addrspace(6) %4, i64 %63
  %65 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %64, i32 0, i32 14, i32 0)
  %66 = mul i64 %44, 2
  %67 = getelementptr i8, ptr addrspace(6) %4, i64 %66
  %68 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %67, i32 0, i32 14, i32 0)
  %69 = mul i64 %47, 2
  %70 = getelementptr i8, ptr addrspace(6) %4, i64 %69
  %71 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %70, i32 0, i32 14, i32 0)
  %72 = mul i64 %50, 2
  %73 = getelementptr i8, ptr addrspace(6) %4, i64 %72
  %74 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %73, i32 0, i32 14, i32 0)
  %75 = mul i64 %53, 2
  %76 = getelementptr i8, ptr addrspace(6) %4, i64 %75
  %77 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %76, i32 0, i32 14, i32 0)
  %78 = mul i64 %56, 2
  %79 = getelementptr i8, ptr addrspace(6) %4, i64 %78
  %80 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %79, i32 0, i32 14, i32 0)
  %81 = mul i64 %30, 256
  %82 = getelementptr float, ptr addrspace(6) %3, i64 %81
  %83 = mul i64 %36, 32
  %84 = getelementptr float, ptr addrspace(6) %3, i64 %83
  %85 = mul i64 %39, 32
  %86 = getelementptr float, ptr addrspace(6) %3, i64 %85
  %87 = mul i64 %42, 32
  %88 = getelementptr float, ptr addrspace(6) %3, i64 %87
  %89 = mul i64 %45, 32
  %90 = getelementptr float, ptr addrspace(6) %3, i64 %89
  %91 = mul i64 %48, 32
  %92 = getelementptr float, ptr addrspace(6) %3, i64 %91
  %93 = mul i64 %51, 32
  %94 = getelementptr float, ptr addrspace(6) %3, i64 %93
  %95 = mul i64 %54, 32
  %96 = getelementptr float, ptr addrspace(6) %3, i64 %95
  %97 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %82, <64 x i32> %21, <256 x i1> %9)
  %98 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %84, <64 x i32> %21, <256 x i1> %9)
  %99 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %86, <64 x i32> %21, <256 x i1> %9)
  %100 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %88, <64 x i32> %21, <256 x i1> %9)
  %101 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %90, <64 x i32> %21, <256 x i1> %9)
  %102 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %92, <64 x i32> %21, <256 x i1> %9)
  %103 = getelementptr float, ptr addrspace(6) %0, i64 %81
  %104 = getelementptr float, ptr addrspace(6) %0, i64 %83
  %105 = getelementptr float, ptr addrspace(6) %0, i64 %85
  %106 = getelementptr float, ptr addrspace(6) %0, i64 %87
  %107 = getelementptr float, ptr addrspace(6) %0, i64 %89
  %108 = getelementptr float, ptr addrspace(6) %0, i64 %91
  %109 = getelementptr float, ptr addrspace(6) %0, i64 %93
  %110 = getelementptr float, ptr addrspace(6) %0, i64 %95
  %111 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %97, float -1.000000e+00, <256 x i1> %9)
  %112 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %59, <256 x i1> %20, i32 0)
  %113 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %98, float -1.000000e+00, <256 x i1> %9)
  %114 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %62, <256 x i1> %20, i32 0)
  %115 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %99, float -1.000000e+00, <256 x i1> %9)
  %116 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %65, <256 x i1> %20, i32 0)
  %117 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %100, float -1.000000e+00, <256 x i1> %9)
  %118 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %68, <256 x i1> %20, i32 0)
  %119 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %101, float -1.000000e+00, <256 x i1> %9)
  %120 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %71, <256 x i1> %20, i32 0)
  %121 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %102, float -1.000000e+00, <256 x i1> %9)
  %122 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %74, <256 x i1> %20, i32 0)
  %123 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %77, <256 x i1> %20, i32 0)
  %124 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %80, <256 x i1> %20, i32 0)
  %125 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %94, <64 x i32> %21, <256 x i1> %9)
  %126 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %96, <64 x i32> %21, <256 x i1> %9)
  %127 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %103, <64 x i32> %21, <256 x i1> %9)
  %128 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %125, float -1.000000e+00, <256 x i1> %9)
  %129 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %126, float -1.000000e+00, <256 x i1> %9)
  %130 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %112, <64 x float> %127, <256 x i1> %9)
  %131 = bitcast <64 x float> %112 to <64 x i32>
  %132 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %131, <64 x i32> %27)
  %133 = bitcast <64 x i32> %132 to <64 x float>
  %134 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %133, <64 x float> %111, <256 x i1> %9)
  %135 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %130, <64 x float> %134, <256 x i1> %9)
  %136 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %134, <64 x float> %130, <256 x i1> %9)
  %137 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %135, <64 x float> %136, <256 x i1> %28)
  %138 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %137, <256 x i1> %9, i32 0, i32 0, i32 0)
  %139 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %104, <64 x i32> %21, <256 x i1> %9)
  %140 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %105, <64 x i32> %21, <256 x i1> %9)
  %141 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %106, <64 x i32> %21, <256 x i1> %9)
  %142 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %107, <64 x i32> %21, <256 x i1> %9)
  %143 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %108, <64 x i32> %21, <256 x i1> %9)
  %144 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %109, <64 x i32> %21, <256 x i1> %9)
  %145 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %110, <64 x i32> %21, <256 x i1> %9)
  %146 = mul i64 %34, 2
  %147 = getelementptr i8, ptr addrspace(6) %4, i64 %146
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %138, ptr addrspace(6) %147, i32 0, i32 7, i32 0, <256 x i1> %9)
  %148 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %114, <64 x float> %139, <256 x i1> %9)
  %149 = bitcast <64 x float> %114 to <64 x i32>
  %150 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %149, <64 x i32> %27)
  %151 = bitcast <64 x i32> %150 to <64 x float>
  %152 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %151, <64 x float> %113, <256 x i1> %9)
  %153 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %116, <64 x float> %140, <256 x i1> %9)
  %154 = bitcast <64 x float> %116 to <64 x i32>
  %155 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %154, <64 x i32> %27)
  %156 = bitcast <64 x i32> %155 to <64 x float>
  %157 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %118, <64 x float> %141, <256 x i1> %9)
  %158 = bitcast <64 x float> %118 to <64 x i32>
  %159 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %158, <64 x i32> %27)
  %160 = bitcast <64 x i32> %159 to <64 x float>
  %161 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %120, <64 x float> %142, <256 x i1> %9)
  %162 = bitcast <64 x float> %120 to <64 x i32>
  %163 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %162, <64 x i32> %27)
  %164 = bitcast <64 x i32> %163 to <64 x float>
  %165 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %122, <64 x float> %143, <256 x i1> %9)
  %166 = bitcast <64 x float> %122 to <64 x i32>
  %167 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %166, <64 x i32> %27)
  %168 = bitcast <64 x i32> %167 to <64 x float>
  %169 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %123, <64 x float> %144, <256 x i1> %9)
  %170 = bitcast <64 x float> %123 to <64 x i32>
  %171 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %170, <64 x i32> %27)
  %172 = bitcast <64 x i32> %171 to <64 x float>
  %173 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %124, <64 x float> %145, <256 x i1> %9)
  %174 = bitcast <64 x float> %124 to <64 x i32>
  %175 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %174, <64 x i32> %27)
  %176 = bitcast <64 x i32> %175 to <64 x float>
  %177 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %176, <64 x float> %129, <256 x i1> %9)
  %178 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %148, <64 x float> %152, <256 x i1> %9)
  %179 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %152, <64 x float> %148, <256 x i1> %9)
  %180 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %156, <64 x float> %115, <256 x i1> %9)
  %181 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %160, <64 x float> %117, <256 x i1> %9)
  %182 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %164, <64 x float> %119, <256 x i1> %9)
  %183 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %168, <64 x float> %121, <256 x i1> %9)
  %184 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %172, <64 x float> %128, <256 x i1> %9)
  %185 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %178, <64 x float> %179, <256 x i1> %28)
  %186 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %153, <64 x float> %180, <256 x i1> %9)
  %187 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %180, <64 x float> %153, <256 x i1> %9)
  %188 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %157, <64 x float> %181, <256 x i1> %9)
  %189 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %181, <64 x float> %157, <256 x i1> %9)
  %190 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %161, <64 x float> %182, <256 x i1> %9)
  %191 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %182, <64 x float> %161, <256 x i1> %9)
  %192 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %165, <64 x float> %183, <256 x i1> %9)
  %193 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %183, <64 x float> %165, <256 x i1> %9)
  %194 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %169, <64 x float> %184, <256 x i1> %9)
  %195 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %184, <64 x float> %169, <256 x i1> %9)
  %196 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %173, <64 x float> %177, <256 x i1> %9)
  %197 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %177, <64 x float> %173, <256 x i1> %9)
  %198 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %186, <64 x float> %187, <256 x i1> %28)
  %199 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %188, <64 x float> %189, <256 x i1> %28)
  %200 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %190, <64 x float> %191, <256 x i1> %28)
  %201 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %192, <64 x float> %193, <256 x i1> %28)
  %202 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %194, <64 x float> %195, <256 x i1> %28)
  %203 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %196, <64 x float> %197, <256 x i1> %28)
  %204 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %185, <256 x i1> %9, i32 0, i32 0, i32 0)
  %205 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %198, <256 x i1> %9, i32 0, i32 0, i32 0)
  %206 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %199, <256 x i1> %9, i32 0, i32 0, i32 0)
  %207 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %200, <256 x i1> %9, i32 0, i32 0, i32 0)
  %208 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %201, <256 x i1> %9, i32 0, i32 0, i32 0)
  %209 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %202, <256 x i1> %9, i32 0, i32 0, i32 0)
  %210 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %203, <256 x i1> %9, i32 0, i32 0, i32 0)
  %211 = mul i64 %38, 2
  %212 = getelementptr i8, ptr addrspace(6) %4, i64 %211
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %204, ptr addrspace(6) %212, i32 0, i32 7, i32 0, <256 x i1> %9)
  call void @llvm.hivm.mem.bar.vld.vst()
  %213 = mul i64 %41, 2
  %214 = getelementptr i8, ptr addrspace(6) %4, i64 %213
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %205, ptr addrspace(6) %214, i32 0, i32 7, i32 0, <256 x i1> %9)
  %215 = mul i64 %44, 2
  %216 = getelementptr i8, ptr addrspace(6) %4, i64 %215
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %206, ptr addrspace(6) %216, i32 0, i32 7, i32 0, <256 x i1> %9)
  %217 = mul i64 %47, 2
  %218 = getelementptr i8, ptr addrspace(6) %4, i64 %217
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %207, ptr addrspace(6) %218, i32 0, i32 7, i32 0, <256 x i1> %9)
  %219 = mul i64 %50, 2
  %220 = getelementptr i8, ptr addrspace(6) %4, i64 %219
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %208, ptr addrspace(6) %220, i32 0, i32 7, i32 0, <256 x i1> %9)
  %221 = mul i64 %53, 2
  %222 = getelementptr i8, ptr addrspace(6) %4, i64 %221
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %209, ptr addrspace(6) %222, i32 0, i32 7, i32 0, <256 x i1> %9)
  %223 = mul i64 %56, 2
  %224 = getelementptr i8, ptr addrspace(6) %4, i64 %223
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %210, ptr addrspace(6) %224, i32 0, i32 7, i32 0, <256 x i1> %9)
  call void @llvm.hivm.mem.bar.vv.all()
  %225 = add i64 %30, 1
  br label %29

226:                                              ; preds = %29
  %227 = srem i64 %11, 8
  %228 = icmp slt i64 %227, 0
  %229 = add i64 %227, 8
  %230 = select i1 %228, i64 %229, i64 %227
  call void @llvm.hivm.mem.bar.vst.vld()
  %231 = mul i64 %19, 8
  br label %232

232:                                              ; preds = %235, %226
  %233 = phi i64 [ %260, %235 ], [ 0, %226 ]
  %234 = icmp slt i64 %233, %230
  br i1 %234, label %235, label %261

235:                                              ; preds = %232
  %236 = add i64 %231, %233
  %237 = mul i64 %236, 512
  %238 = add i64 %237, 448
  %239 = mul i64 %238, 2
  %240 = getelementptr i8, ptr addrspace(6) %4, i64 %239
  %241 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %240, i32 0, i32 14, i32 0)
  %242 = mul i64 %236, 32
  %243 = getelementptr float, ptr addrspace(6) %3, i64 %242
  %244 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %243, <64 x i32> %21, <256 x i1> %9)
  %245 = getelementptr float, ptr addrspace(6) %0, i64 %242
  %246 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %245, <64 x i32> %21, <256 x i1> %9)
  %247 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %241, <256 x i1> %20, i32 0)
  %248 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %244, float -1.000000e+00, <256 x i1> %9)
  %249 = bitcast <64 x float> %247 to <64 x i32>
  %250 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %249, <64 x i32> %27)
  %251 = bitcast <64 x i32> %250 to <64 x float>
  %252 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %247, <64 x float> %246, <256 x i1> %9)
  %253 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %251, <64 x float> %248, <256 x i1> %9)
  %254 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %252, <64 x float> %253, <256 x i1> %9)
  %255 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %253, <64 x float> %252, <256 x i1> %9)
  %256 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %254, <64 x float> %255, <256 x i1> %28)
  %257 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %256, <256 x i1> %9, i32 0, i32 0, i32 0)
  %258 = mul i64 %238, 2
  %259 = getelementptr i8, ptr addrspace(6) %4, i64 %258
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %257, ptr addrspace(6) %259, i32 0, i32 7, i32 0, <256 x i1> %9)
  call void @llvm.hivm.mem.bar.vv.all()
  %260 = add i64 %233, 1
  br label %232

261:                                              ; preds = %232
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %261
  %262 = add i64 %6, 1
  br label %5, !llvm.loop !1

263:                                              ; preds = %5
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
