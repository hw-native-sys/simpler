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

declare void @llvm.hivm.mem.bar.vld.vst()

declare void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

declare void @llvm.hivm.mem.bar.vst.vld()

define void @__pypto_vf_quant_o_vf_pypto_1_0(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr float, ptr addrspace(6) %0, i64 30760
  %4 = getelementptr bfloat, ptr addrspace(6) %0, i64 20560
  br label %5

5:                                                ; preds = %aivscope.latch, %2
  %6 = phi i64 [ %261, %aivscope.latch ], [ 0, %2 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %262

8:                                                ; preds = %5
  %9 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %10 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %11 = sdiv i64 %1, 8
  %12 = mul i64 %11, 8
  %13 = icmp ne i64 %1, %12
  %14 = icmp slt i64 %1, 0
  %15 = icmp ne i1 %14, false
  %16 = and i1 %13, %15
  %17 = add i64 %11, -1
  %18 = select i1 %16, i64 %17, i64 %11
  %19 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %20 = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %10, i16 1, <256 x i1> %9)
  %21 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 1, <256 x i1> %9, i32 1)
  %22 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %20, i16 1, <256 x i1> %9)
  %23 = call <64 x i32> @llvm.hivm.vadd.u.x.v64i32(<64 x i32> %10, <64 x i32> %21, <256 x i1> %9)
  %24 = call <64 x i32> @llvm.hivm.vsub.u.x.v64i32(<64 x i32> %10, <64 x i32> %22, <256 x i1> %9)
  %25 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %24, i16 1, <256 x i1> %9)
  %26 = call <64 x i32> @llvm.hivm.vsub.u.x.v64i32(<64 x i32> %23, <64 x i32> %25, <256 x i1> %9)
  %27 = call <256 x i1> @llvm.hivm.vcmp.gt.u.z.v64i32(<64 x i32> %26, <64 x i32> %10, <256 x i1> %9)
  br label %28

28:                                               ; preds = %31, %8
  %29 = phi i64 [ %224, %31 ], [ 0, %8 ]
  %30 = icmp slt i64 %29, %18
  br i1 %30, label %31, label %225

31:                                               ; preds = %28
  %32 = mul i64 %29, 4096
  %33 = add i64 %32, 448
  %34 = mul i64 %29, 8
  %35 = add i64 %34, 1
  %36 = mul i64 %35, 512
  %37 = add i64 %36, 448
  %38 = add i64 %34, 2
  %39 = mul i64 %38, 512
  %40 = add i64 %39, 448
  %41 = add i64 %34, 3
  %42 = mul i64 %41, 512
  %43 = add i64 %42, 448
  %44 = add i64 %34, 4
  %45 = mul i64 %44, 512
  %46 = add i64 %45, 448
  %47 = add i64 %34, 5
  %48 = mul i64 %47, 512
  %49 = add i64 %48, 448
  %50 = add i64 %34, 6
  %51 = mul i64 %50, 512
  %52 = add i64 %51, 448
  %53 = add i64 %34, 7
  %54 = mul i64 %53, 512
  %55 = add i64 %54, 448
  %56 = mul i64 %33, 2
  %57 = getelementptr i8, ptr addrspace(6) %4, i64 %56
  %58 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %57, i32 0, i32 14, i32 0)
  %59 = mul i64 %37, 2
  %60 = getelementptr i8, ptr addrspace(6) %4, i64 %59
  %61 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %60, i32 0, i32 14, i32 0)
  %62 = mul i64 %40, 2
  %63 = getelementptr i8, ptr addrspace(6) %4, i64 %62
  %64 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %63, i32 0, i32 14, i32 0)
  %65 = mul i64 %43, 2
  %66 = getelementptr i8, ptr addrspace(6) %4, i64 %65
  %67 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %66, i32 0, i32 14, i32 0)
  %68 = mul i64 %46, 2
  %69 = getelementptr i8, ptr addrspace(6) %4, i64 %68
  %70 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %69, i32 0, i32 14, i32 0)
  %71 = mul i64 %49, 2
  %72 = getelementptr i8, ptr addrspace(6) %4, i64 %71
  %73 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %72, i32 0, i32 14, i32 0)
  %74 = mul i64 %52, 2
  %75 = getelementptr i8, ptr addrspace(6) %4, i64 %74
  %76 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %75, i32 0, i32 14, i32 0)
  %77 = mul i64 %55, 2
  %78 = getelementptr i8, ptr addrspace(6) %4, i64 %77
  %79 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %78, i32 0, i32 14, i32 0)
  %80 = mul i64 %29, 256
  %81 = getelementptr float, ptr addrspace(6) %3, i64 %80
  %82 = mul i64 %35, 32
  %83 = getelementptr float, ptr addrspace(6) %3, i64 %82
  %84 = mul i64 %38, 32
  %85 = getelementptr float, ptr addrspace(6) %3, i64 %84
  %86 = mul i64 %41, 32
  %87 = getelementptr float, ptr addrspace(6) %3, i64 %86
  %88 = mul i64 %44, 32
  %89 = getelementptr float, ptr addrspace(6) %3, i64 %88
  %90 = mul i64 %47, 32
  %91 = getelementptr float, ptr addrspace(6) %3, i64 %90
  %92 = mul i64 %50, 32
  %93 = getelementptr float, ptr addrspace(6) %3, i64 %92
  %94 = mul i64 %53, 32
  %95 = getelementptr float, ptr addrspace(6) %3, i64 %94
  %96 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %81, <64 x i32> %20, <256 x i1> %9)
  %97 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %83, <64 x i32> %20, <256 x i1> %9)
  %98 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %85, <64 x i32> %20, <256 x i1> %9)
  %99 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %87, <64 x i32> %20, <256 x i1> %9)
  %100 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %89, <64 x i32> %20, <256 x i1> %9)
  %101 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %91, <64 x i32> %20, <256 x i1> %9)
  %102 = getelementptr float, ptr addrspace(6) %0, i64 %80
  %103 = getelementptr float, ptr addrspace(6) %0, i64 %82
  %104 = getelementptr float, ptr addrspace(6) %0, i64 %84
  %105 = getelementptr float, ptr addrspace(6) %0, i64 %86
  %106 = getelementptr float, ptr addrspace(6) %0, i64 %88
  %107 = getelementptr float, ptr addrspace(6) %0, i64 %90
  %108 = getelementptr float, ptr addrspace(6) %0, i64 %92
  %109 = getelementptr float, ptr addrspace(6) %0, i64 %94
  %110 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %96, float -1.000000e+00, <256 x i1> %9)
  %111 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %58, <256 x i1> %19, i32 0)
  %112 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %97, float -1.000000e+00, <256 x i1> %9)
  %113 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %61, <256 x i1> %19, i32 0)
  %114 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %98, float -1.000000e+00, <256 x i1> %9)
  %115 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %64, <256 x i1> %19, i32 0)
  %116 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %99, float -1.000000e+00, <256 x i1> %9)
  %117 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %67, <256 x i1> %19, i32 0)
  %118 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %100, float -1.000000e+00, <256 x i1> %9)
  %119 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %70, <256 x i1> %19, i32 0)
  %120 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %101, float -1.000000e+00, <256 x i1> %9)
  %121 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %73, <256 x i1> %19, i32 0)
  %122 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %76, <256 x i1> %19, i32 0)
  %123 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %79, <256 x i1> %19, i32 0)
  %124 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %93, <64 x i32> %20, <256 x i1> %9)
  %125 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %95, <64 x i32> %20, <256 x i1> %9)
  %126 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %102, <64 x i32> %20, <256 x i1> %9)
  %127 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %124, float -1.000000e+00, <256 x i1> %9)
  %128 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %125, float -1.000000e+00, <256 x i1> %9)
  %129 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %111, <64 x float> %126, <256 x i1> %9)
  %130 = bitcast <64 x float> %111 to <64 x i32>
  %131 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %130, <64 x i32> %26)
  %132 = bitcast <64 x i32> %131 to <64 x float>
  %133 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %132, <64 x float> %110, <256 x i1> %9)
  %134 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %129, <64 x float> %133, <256 x i1> %9)
  %135 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %133, <64 x float> %129, <256 x i1> %9)
  %136 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %134, <64 x float> %135, <256 x i1> %27)
  %137 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %136, <256 x i1> %9, i32 0, i32 0, i32 0)
  %138 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %103, <64 x i32> %20, <256 x i1> %9)
  %139 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %113, <64 x float> %138, <256 x i1> %9)
  %140 = bitcast <64 x float> %113 to <64 x i32>
  %141 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %140, <64 x i32> %26)
  %142 = bitcast <64 x i32> %141 to <64 x float>
  %143 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %142, <64 x float> %112, <256 x i1> %9)
  %144 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %104, <64 x i32> %20, <256 x i1> %9)
  %145 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %115, <64 x float> %144, <256 x i1> %9)
  %146 = bitcast <64 x float> %115 to <64 x i32>
  %147 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %146, <64 x i32> %26)
  %148 = bitcast <64 x i32> %147 to <64 x float>
  %149 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %148, <64 x float> %114, <256 x i1> %9)
  %150 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %105, <64 x i32> %20, <256 x i1> %9)
  %151 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %117, <64 x float> %150, <256 x i1> %9)
  %152 = bitcast <64 x float> %117 to <64 x i32>
  %153 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %152, <64 x i32> %26)
  %154 = bitcast <64 x i32> %153 to <64 x float>
  %155 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %154, <64 x float> %116, <256 x i1> %9)
  %156 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %106, <64 x i32> %20, <256 x i1> %9)
  %157 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %119, <64 x float> %156, <256 x i1> %9)
  %158 = bitcast <64 x float> %119 to <64 x i32>
  %159 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %158, <64 x i32> %26)
  %160 = bitcast <64 x i32> %159 to <64 x float>
  %161 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %160, <64 x float> %118, <256 x i1> %9)
  %162 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %107, <64 x i32> %20, <256 x i1> %9)
  %163 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %121, <64 x float> %162, <256 x i1> %9)
  %164 = bitcast <64 x float> %121 to <64 x i32>
  %165 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %164, <64 x i32> %26)
  %166 = bitcast <64 x i32> %165 to <64 x float>
  %167 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %166, <64 x float> %120, <256 x i1> %9)
  %168 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %108, <64 x i32> %20, <256 x i1> %9)
  %169 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %122, <64 x float> %168, <256 x i1> %9)
  %170 = bitcast <64 x float> %122 to <64 x i32>
  %171 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %170, <64 x i32> %26)
  %172 = bitcast <64 x i32> %171 to <64 x float>
  %173 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %172, <64 x float> %127, <256 x i1> %9)
  %174 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %109, <64 x i32> %20, <256 x i1> %9)
  %175 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %123, <64 x float> %174, <256 x i1> %9)
  %176 = bitcast <64 x float> %123 to <64 x i32>
  %177 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %176, <64 x i32> %26)
  %178 = bitcast <64 x i32> %177 to <64 x float>
  %179 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %178, <64 x float> %128, <256 x i1> %9)
  %180 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %139, <64 x float> %143, <256 x i1> %9)
  %181 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %143, <64 x float> %139, <256 x i1> %9)
  %182 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %180, <64 x float> %181, <256 x i1> %27)
  %183 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %182, <256 x i1> %9, i32 0, i32 0, i32 0)
  %184 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %145, <64 x float> %149, <256 x i1> %9)
  %185 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %149, <64 x float> %145, <256 x i1> %9)
  %186 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %184, <64 x float> %185, <256 x i1> %27)
  %187 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %151, <64 x float> %155, <256 x i1> %9)
  %188 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %155, <64 x float> %151, <256 x i1> %9)
  %189 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %157, <64 x float> %161, <256 x i1> %9)
  %190 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %161, <64 x float> %157, <256 x i1> %9)
  %191 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %163, <64 x float> %167, <256 x i1> %9)
  %192 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %167, <64 x float> %163, <256 x i1> %9)
  %193 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %169, <64 x float> %173, <256 x i1> %9)
  %194 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %173, <64 x float> %169, <256 x i1> %9)
  %195 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %175, <64 x float> %179, <256 x i1> %9)
  %196 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %179, <64 x float> %175, <256 x i1> %9)
  %197 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %187, <64 x float> %188, <256 x i1> %27)
  %198 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %189, <64 x float> %190, <256 x i1> %27)
  %199 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %191, <64 x float> %192, <256 x i1> %27)
  %200 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %193, <64 x float> %194, <256 x i1> %27)
  %201 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %195, <64 x float> %196, <256 x i1> %27)
  %202 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %186, <256 x i1> %9, i32 0, i32 0, i32 0)
  %203 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %197, <256 x i1> %9, i32 0, i32 0, i32 0)
  %204 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %198, <256 x i1> %9, i32 0, i32 0, i32 0)
  %205 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %199, <256 x i1> %9, i32 0, i32 0, i32 0)
  %206 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %200, <256 x i1> %9, i32 0, i32 0, i32 0)
  %207 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %201, <256 x i1> %9, i32 0, i32 0, i32 0)
  call void @llvm.hivm.mem.bar.vld.vst()
  %208 = mul i64 %33, 2
  %209 = getelementptr i8, ptr addrspace(6) %4, i64 %208
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %137, ptr addrspace(6) %209, i32 0, i32 7, i32 0, <256 x i1> %9)
  call void @llvm.hivm.mem.bar.vv.all()
  %210 = mul i64 %37, 2
  %211 = getelementptr i8, ptr addrspace(6) %4, i64 %210
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %183, ptr addrspace(6) %211, i32 0, i32 7, i32 0, <256 x i1> %9)
  call void @llvm.hivm.mem.bar.vv.all()
  %212 = mul i64 %40, 2
  %213 = getelementptr i8, ptr addrspace(6) %4, i64 %212
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %202, ptr addrspace(6) %213, i32 0, i32 7, i32 0, <256 x i1> %9)
  call void @llvm.hivm.mem.bar.vv.all()
  %214 = mul i64 %43, 2
  %215 = getelementptr i8, ptr addrspace(6) %4, i64 %214
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %203, ptr addrspace(6) %215, i32 0, i32 7, i32 0, <256 x i1> %9)
  call void @llvm.hivm.mem.bar.vv.all()
  %216 = mul i64 %46, 2
  %217 = getelementptr i8, ptr addrspace(6) %4, i64 %216
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %204, ptr addrspace(6) %217, i32 0, i32 7, i32 0, <256 x i1> %9)
  call void @llvm.hivm.mem.bar.vv.all()
  %218 = mul i64 %49, 2
  %219 = getelementptr i8, ptr addrspace(6) %4, i64 %218
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %205, ptr addrspace(6) %219, i32 0, i32 7, i32 0, <256 x i1> %9)
  call void @llvm.hivm.mem.bar.vv.all()
  %220 = mul i64 %52, 2
  %221 = getelementptr i8, ptr addrspace(6) %4, i64 %220
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %206, ptr addrspace(6) %221, i32 0, i32 7, i32 0, <256 x i1> %9)
  call void @llvm.hivm.mem.bar.vv.all()
  %222 = mul i64 %55, 2
  %223 = getelementptr i8, ptr addrspace(6) %4, i64 %222
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %207, ptr addrspace(6) %223, i32 0, i32 7, i32 0, <256 x i1> %9)
  call void @llvm.hivm.mem.bar.vv.all()
  %224 = add i64 %29, 1
  br label %28

225:                                              ; preds = %28
  %226 = srem i64 %1, 8
  %227 = icmp slt i64 %226, 0
  %228 = add i64 %226, 8
  %229 = select i1 %227, i64 %228, i64 %226
  call void @llvm.hivm.mem.bar.vst.vld()
  %230 = mul i64 %18, 8
  br label %231

231:                                              ; preds = %234, %225
  %232 = phi i64 [ %259, %234 ], [ 0, %225 ]
  %233 = icmp slt i64 %232, %229
  br i1 %233, label %234, label %260

234:                                              ; preds = %231
  %235 = add i64 %230, %232
  %236 = mul i64 %235, 512
  %237 = add i64 %236, 448
  %238 = mul i64 %237, 2
  %239 = getelementptr i8, ptr addrspace(6) %4, i64 %238
  %240 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %239, i32 0, i32 14, i32 0)
  %241 = mul i64 %235, 32
  %242 = getelementptr float, ptr addrspace(6) %3, i64 %241
  %243 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %242, <64 x i32> %20, <256 x i1> %9)
  %244 = getelementptr float, ptr addrspace(6) %0, i64 %241
  %245 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %244, <64 x i32> %20, <256 x i1> %9)
  %246 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %240, <256 x i1> %19, i32 0)
  %247 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %243, float -1.000000e+00, <256 x i1> %9)
  %248 = bitcast <64 x float> %246 to <64 x i32>
  %249 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %248, <64 x i32> %26)
  %250 = bitcast <64 x i32> %249 to <64 x float>
  %251 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %246, <64 x float> %245, <256 x i1> %9)
  %252 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %250, <64 x float> %247, <256 x i1> %9)
  %253 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %251, <64 x float> %252, <256 x i1> %9)
  %254 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %252, <64 x float> %251, <256 x i1> %9)
  %255 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %253, <64 x float> %254, <256 x i1> %27)
  %256 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %255, <256 x i1> %9, i32 0, i32 0, i32 0)
  %257 = mul i64 %237, 2
  %258 = getelementptr i8, ptr addrspace(6) %4, i64 %257
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %256, ptr addrspace(6) %258, i32 0, i32 7, i32 0, <256 x i1> %9)
  call void @llvm.hivm.mem.bar.vv.all()
  %259 = add i64 %232, 1
  br label %231

260:                                              ; preds = %231
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %260
  %261 = add i64 %6, 1
  br label %5, !llvm.loop !1

262:                                              ; preds = %5
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
