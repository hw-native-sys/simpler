; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare void @llvm.hivm.mem.bar.vld.vst()

declare { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_hc_collapse_norm_5_2(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr float, ptr addrspace(6) %0, i64 30720
  %4 = getelementptr bfloat, ptr addrspace(6) %0, i64 40960
  %5 = getelementptr float, ptr addrspace(6) %0, i64 25600
  br label %6

6:                                                ; preds = %aivscope.latch, %2
  %7 = phi i64 [ %82, %aivscope.latch ], [ 0, %2 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %83

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %11 = add i64 %1, 1
  %12 = mul i64 %11, 4
  %13 = add i64 %12, 1
  %14 = add i64 %12, 2
  %15 = add i64 %12, 3
  %16 = mul i64 %12, 4
  %17 = getelementptr i8, ptr addrspace(6) %3, i64 %16
  %18 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %17, i32 0, i32 3, i32 0)
  %19 = mul i64 %13, 4
  %20 = getelementptr i8, ptr addrspace(6) %3, i64 %19
  %21 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %20, i32 0, i32 3, i32 0)
  %22 = mul i64 %14, 4
  %23 = getelementptr i8, ptr addrspace(6) %3, i64 %22
  %24 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %23, i32 0, i32 3, i32 0)
  %25 = mul i64 %15, 4
  %26 = getelementptr i8, ptr addrspace(6) %3, i64 %25
  %27 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %26, i32 0, i32 3, i32 0)
  %28 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0.000000e+00, <256 x i1> %10, i32 1)
  call void @llvm.hivm.mem.bar.vld.vst()
  %29 = getelementptr float, ptr addrspace(6) %0, i64 0
  %30 = getelementptr float, ptr addrspace(6) %0, i64 5120
  %31 = getelementptr float, ptr addrspace(6) %0, i64 10240
  %32 = getelementptr float, ptr addrspace(6) %0, i64 15360
  %33 = getelementptr bfloat, ptr addrspace(6) %4, i64 0
  br label %34

34:                                               ; preds = %43, %9
  %35 = phi i16 [ %73, %43 ], [ 0, %9 ]
  %36 = phi <64 x float> [ %70, %43 ], [ %28, %9 ]
  %37 = phi ptr addrspace(6) [ %46, %43 ], [ %29, %9 ]
  %38 = phi ptr addrspace(6) [ %49, %43 ], [ %30, %9 ]
  %39 = phi ptr addrspace(6) [ %52, %43 ], [ %31, %9 ]
  %40 = phi ptr addrspace(6) [ %55, %43 ], [ %32, %9 ]
  %41 = phi ptr addrspace(6) [ %72, %43 ], [ %33, %9 ]
  %42 = icmp slt i16 %35, 80
  br i1 %42, label %43, label %74

43:                                               ; preds = %34
  %44 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %37, i32 256, i32 0, i32 1)
  %45 = extractvalue { <64 x float>, ptr addrspace(6) } %44, 0
  %46 = extractvalue { <64 x float>, ptr addrspace(6) } %44, 1
  %47 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %38, i32 256, i32 0, i32 1)
  %48 = extractvalue { <64 x float>, ptr addrspace(6) } %47, 0
  %49 = extractvalue { <64 x float>, ptr addrspace(6) } %47, 1
  %50 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %39, i32 256, i32 0, i32 1)
  %51 = extractvalue { <64 x float>, ptr addrspace(6) } %50, 0
  %52 = extractvalue { <64 x float>, ptr addrspace(6) } %50, 1
  %53 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %40, i32 256, i32 0, i32 1)
  %54 = extractvalue { <64 x float>, ptr addrspace(6) } %53, 0
  %55 = extractvalue { <64 x float>, ptr addrspace(6) } %53, 1
  %56 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %45, <64 x float> %18, <256 x i1> %10)
  %57 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %48, <64 x float> %21, <256 x i1> %10)
  %58 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %51, <64 x float> %24, <256 x i1> %10)
  %59 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %45, <64 x float> %45, <256 x i1> %10)
  %60 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %48, <64 x float> %48, <256 x i1> %10)
  %61 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %51, <64 x float> %51, <256 x i1> %10)
  %62 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %54, <64 x float> %27, <256 x i1> %10)
  %63 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %54, <64 x float> %54, <256 x i1> %10)
  %64 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %56, <64 x float> %57, <256 x i1> %10)
  %65 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %59, <64 x float> %60, <256 x i1> %10)
  %66 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %61, <64 x float> %63, <256 x i1> %10)
  %67 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %64, <64 x float> %58, <256 x i1> %10)
  %68 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %65, <64 x float> %66, <256 x i1> %10)
  %69 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %67, <64 x float> %62, <256 x i1> %10)
  %70 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %36, <64 x float> %68, <256 x i1> %10)
  %71 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %69, <256 x i1> %10, i32 0, i32 0, i32 0)
  %72 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat> %71, ptr addrspace(6) %41, i32 128, i32 7, i32 1, <256 x i1> %10)
  %73 = add i16 %35, 1
  br label %34

74:                                               ; preds = %34
  %75 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %36, <256 x i1> %10)
  %76 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.000000e+00, <256 x i1> %10, i32 1)
  %77 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %75, <256 x i1> %10, i32 1)
  %78 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %77, float 0x3F099999A0000000, <256 x i1> %10)
  %79 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %78, float 0x3EB0C6F7A0000000, <256 x i1> %10)
  %80 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %76, <64 x float> %79, <256 x i1> %10)
  %81 = call <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float> %80, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %81, ptr addrspace(6) %5, i32 0, i32 2, i32 0, <256 x i1> %10)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %74
  %82 = add i64 %7, 1
  br label %6, !llvm.loop !1

83:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
