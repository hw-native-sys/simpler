; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x bfloat> @llvm.hivm.vdups.z.v128bf16(bfloat, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat>, <128 x bfloat>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat>, <128 x bfloat>, <128 x bfloat>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare void @llvm.hivm.mem.bar.vld.vst()

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__score_short_vector_1(ptr addrspace(6) %0, i64 %1, i64 %2) #0 {
  %4 = getelementptr bfloat, ptr addrspace(6) %0, i64 100352
  %5 = getelementptr i16, ptr addrspace(6) %0, i64 99328
  br label %6

6:                                                ; preds = %aivscope.latch, %3
  %7 = phi i64 [ %71, %aivscope.latch ], [ 0, %3 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %72

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %11 = mul i64 %1, 64
  %12 = mul i64 %2, 32
  %13 = call <128 x bfloat> @llvm.hivm.vdups.z.v128bf16(bfloat 0xR0000, <256 x i1> %10, i32 1)
  %14 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 -32768, <256 x i1> %10, i32 1)
  br label %15

15:                                               ; preds = %22, %9
  %16 = phi i16 [ %53, %22 ], [ 0, %9 ]
  %17 = phi <128 x bfloat> [ %49, %22 ], [ %13, %9 ]
  %18 = phi <128 x bfloat> [ %50, %22 ], [ %13, %9 ]
  %19 = phi <128 x bfloat> [ %51, %22 ], [ %13, %9 ]
  %20 = phi <128 x bfloat> [ %52, %22 ], [ %13, %9 ]
  %21 = icmp slt i16 %16, 32
  br i1 %21, label %22, label %54

22:                                               ; preds = %15
  %23 = sext i16 %16 to i64
  %24 = add i64 %11, %23
  %25 = mul i64 %24, 512
  %26 = add i64 %25, 128
  %27 = add i64 %25, 256
  %28 = add i64 %25, 384
  %29 = mul i64 %25, 2
  %30 = getelementptr i8, ptr addrspace(6) %0, i64 %29
  %31 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %30, i32 0, i32 0, i32 0)
  %32 = mul i64 %26, 2
  %33 = getelementptr i8, ptr addrspace(6) %0, i64 %32
  %34 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %33, i32 0, i32 0, i32 0)
  %35 = mul i64 %27, 2
  %36 = getelementptr i8, ptr addrspace(6) %0, i64 %35
  %37 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %36, i32 0, i32 0, i32 0)
  %38 = mul i64 %28, 2
  %39 = getelementptr i8, ptr addrspace(6) %0, i64 %38
  %40 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %39, i32 0, i32 0, i32 0)
  %41 = add i64 %12, %23
  %42 = mul i64 %41, 2
  %43 = getelementptr i8, ptr addrspace(6) %4, i64 %42
  %44 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %43, i32 0, i32 2, i32 0)
  %45 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %31, <128 x bfloat> %13, <256 x i1> %10)
  %46 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %34, <128 x bfloat> %13, <256 x i1> %10)
  %47 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %37, <128 x bfloat> %13, <256 x i1> %10)
  %48 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %40, <128 x bfloat> %13, <256 x i1> %10)
  %49 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %17, <128 x bfloat> %45, <128 x bfloat> %44, <256 x i1> %10)
  %50 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %18, <128 x bfloat> %46, <128 x bfloat> %44, <256 x i1> %10)
  %51 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %19, <128 x bfloat> %47, <128 x bfloat> %44, <256 x i1> %10)
  %52 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %20, <128 x bfloat> %48, <128 x bfloat> %44, <256 x i1> %10)
  %53 = add i16 %16, 1
  br label %15

54:                                               ; preds = %15
  %55 = bitcast <128 x bfloat> %17 to <128 x i16>
  %56 = call <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16> %55, i16 15, <256 x i1> %10)
  %57 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %14, <128 x i16> %56, <256 x i1> %10)
  %58 = call <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16> %55, <128 x i16> %57, <256 x i1> %10)
  call void @llvm.hivm.mem.bar.vld.vst()
  %59 = bitcast <128 x bfloat> %18 to <128 x i16>
  %60 = bitcast <128 x bfloat> %19 to <128 x i16>
  %61 = bitcast <128 x bfloat> %20 to <128 x i16>
  %62 = call <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16> %59, i16 15, <256 x i1> %10)
  %63 = call <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16> %60, i16 15, <256 x i1> %10)
  %64 = call <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16> %61, i16 15, <256 x i1> %10)
  %65 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %14, <128 x i16> %62, <256 x i1> %10)
  %66 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %14, <128 x i16> %63, <256 x i1> %10)
  %67 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %14, <128 x i16> %64, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %58, ptr addrspace(6) %5, i32 0, i32 1, i32 0, <256 x i1> %10)
  %68 = call <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16> %59, <128 x i16> %65, <256 x i1> %10)
  %69 = call <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16> %60, <128 x i16> %66, <256 x i1> %10)
  %70 = call <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16> %61, <128 x i16> %67, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %68, ptr addrspace(6) %5, i32 256, i32 1, i32 0, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %69, ptr addrspace(6) %5, i32 512, i32 1, i32 0, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %70, ptr addrspace(6) %5, i32 768, i32 1, i32 0, <256 x i1> %10)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %54
  %71 = add i64 %7, 1
  br label %6, !llvm.loop !1

72:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
